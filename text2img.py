import argparse
import torch
from diffusers import (
    AutoPipelineForText2Image,
    DiffusionPipeline,
    FluxPipeline,
    DPMSolverMultistepScheduler
)
from PIL import Image
import os

def main():
    parser = argparse.ArgumentParser(description="Generate an image based on a text prompt.")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt for the generation.")
    parser.add_argument("--output", type=str, default="output.png", help="Path to save the generated image.")
    parser.add_argument("--guidance_scale", type=float, default=7.5, help="Guidance scale (how much to follow the prompt).")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of inference steps. Higher means better quality but slower.")
    parser.add_argument("--model", type=str, default="black-forest-labs/FLUX.2-klein-4B", help="Hugging Face model ID.")
    parser.add_argument("--width", type=int, default=1024, help="Output width.")
    parser.add_argument("--height", type=int, default=1024, help="Output height.")
    
    args = parser.parse_args()

    # Determine pipeline type
    model_lower = args.model.lower()
    is_xl = "xl" in model_lower
    is_flux = "flux" in model_lower
    is_flux2 = "flux.2" in model_lower
    
    # Device and Precision selection
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16 if (is_flux or is_flux2) else torch.float16
    elif torch.backends.mps.is_available():
        device = "mps"
        # Flux/SDXL often prefer bfloat16 or float32 on Mac
        if is_flux or is_flux2:
            dtype = torch.bfloat16 
        elif is_xl:
            dtype = torch.float32
        else:
            dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32
    
    print(f"Using device: {device} with dtype: {dtype}")
    print(f"Model type: {'Flux.2' if is_flux2 else 'Flux' if is_flux else 'SDXL' if is_xl else 'SD v1.5/2.1'}")

    # Load the pipeline
    print(f"Loading model: {args.model}...")
    
    # Use variant="fp16" only if we are using float16 and it's not Flux
    variant = "fp16" if (dtype == torch.float16 and not (is_flux or is_flux2)) else None
    
    load_kwargs = {
        "torch_dtype": dtype,
        "use_safetensors": True,
        "trust_remote_code": True,
    }
    if variant:
        load_kwargs["variant"] = variant

    try:
        # Try to load the model.
        pipe = AutoPipelineForText2Image.from_pretrained(args.model, **load_kwargs).to(device)
    except Exception as e:
        print(f"Standard loading failed ({e}). Attempting manual pipeline selection...")
        try:
            # Fallback for Flux architectures
            if "flux" in model_lower:
                pipe = FluxPipeline.from_pretrained(args.model, **load_kwargs).to(device)
            else:
                pipe = DiffusionPipeline.from_pretrained(args.model, **load_kwargs).to(device)
        except Exception as e2:
            print(f"All loading attempts failed: {e2}")
            print("\nCRITICAL: FLUX.2 Klein models require Python 3.10+ and the latest diffusers (0.37+).")
            return

    # Use a more stable scheduler for SDXL on MPS
    if is_xl and device == "mps" and not (is_flux or is_flux2):
        print("Switching to DPMSolverMultistepScheduler for stability...")
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # Disable safety checker if it exists
    if hasattr(pipe, "safety_checker") and pipe.safety_checker is not None:
        pipe.safety_checker = None
    
    # Performance optimization
    if device == "mps":
        if is_flux or is_flux2:
            try:
                # Some Flux models support cpu offload for huge memory savings
                pipe.enable_model_cpu_offload()
            except:
                pipe.enable_attention_slicing()
        else:
            pipe.enable_attention_slicing()
    elif device == "cuda" and torch.cuda.get_device_properties(0).total_memory < 12 * 1024**3:
        pipe.enable_attention_slicing()

    # Generate image
    print(f"Generating image ({args.width}x{args.height}) with prompt: '{args.prompt}'...")
    
    # Common generation kwargs
    gen_kwargs = {
        "prompt": args.prompt,
        "num_inference_steps": args.num_inference_steps,
        "width": args.width,
        "height": args.height,
    }
    
    # Flux doesn't use guidance_scale in the same way (schnell and klein use low values)
    if not (is_flux or is_flux2):
        gen_kwargs["guidance_scale"] = args.guidance_scale
    elif is_flux2:
        # Flux.2 Klein typically uses guidance_scale around 1.0 or 0.0
        gen_kwargs["guidance_scale"] = args.guidance_scale if args.guidance_scale != 7.5 else 1.0

    # Use autocast only for CUDA. MPS handles precision via the pipeline's torch_dtype.
    if device == "cuda":
        with torch.autocast("cuda"):
            image = pipe(**gen_kwargs).images[0]
    else:
        # On MPS or CPU, we run without explicit autocast context
        image = pipe(**gen_kwargs).images[0]

    # Save output
    image.save(args.output)
    print(f"Result saved to {args.output}")

if __name__ == "__main__":
    main()
