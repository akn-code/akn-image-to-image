import argparse
import torch
import os

# Enable MPS fallback for unsupported operations
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

from diffusers import I2VGenXLPipeline
from diffusers.utils import load_image, export_to_video
from PIL import Image
import os

def main():
    parser = argparse.ArgumentParser(description="Generate a video based on an input image and a text prompt using I2VGen-XL.")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image.")
    parser.add_argument("--prompt", type=str, default="Soft movement, high quality, cinematic", help="Text prompt to guide the video generation.")
    parser.add_argument("--output", type=str, default="output.mp4", help="Path to save the generated video.")
    parser.add_argument("--model", type=str, default="ali-vilab/i2vgen-xl", help="Hugging Face model ID.")
    parser.add_argument("--num_frames", type=int, default=16, help="Number of frames to generate.")
    parser.add_argument("--fps", type=int, default=8, help="Frames per second for the output video.")
    parser.add_argument("--guidance_scale", type=float, default=9.0, help="Guidance scale for the prompt.")
    parser.add_argument("--width", type=int, default=704, help="Output width.")
    parser.add_argument("--height", type=int, default=448, help="Output height.")
    
    args = parser.parse_args()

    # Device and Precision selection
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
    elif torch.backends.mps.is_available():
        device = "mps"
        # bfloat16 is more stable for video models on Mac Studio
        dtype = torch.float16 if torch.cuda.is_available() else torch.bfloat16
    else:
        device = "cpu"
        dtype = torch.float32
    
    print(f"Using device: {device} with dtype: {dtype}")

    # Load the pipeline
    print(f"Loading model: {args.model}...")
    
    load_kwargs = {
        "torch_dtype": dtype,
        "use_safetensors": True,
    }

    try:
        # Load without .to(device) to let offload manage it
        pipe = I2VGenXLPipeline.from_pretrained(args.model, **load_kwargs)
    except Exception as e:
        print(f"Loading failed: {e}")
        return

    # Performance optimization
    if device == "mps":
        # CPU offload is much safer for avoiding MPS stride/view errors
        pipe.enable_model_cpu_offload(device=torch.device("mps"))
        pipe.enable_attention_slicing()
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
    elif device == "cuda":
        pipe.enable_model_cpu_offload()

    # Pre-process image
    if not os.path.exists(args.image):
        print(f"Error: Image path '{args.image}' does not exist.")
        return

    image = load_image(args.image).convert("RGB")
    # I2VGen-XL is optimized for 704x448 by default
    image = image.resize((args.width, args.height))

    # Generate video
    print(f"Generating video with prompt: '{args.prompt}'...")
    
    generator = torch.manual_seed(42)
    
    try:
        frames = pipe(
            prompt=args.prompt,
            image=image,
            num_frames=args.num_frames,
            guidance_scale=args.guidance_scale,
            generator=generator,
            negative_prompt="distorted, low quality, noisy, blurry"
        ).frames[0]

        # Save output
        export_to_video(frames, args.output, fps=args.fps)
        print(f"Result saved to {args.output}")
    except Exception as e:
        print(f"Generation failed: {e}")

if __name__ == "__main__":
    main()
