import argparse
import torch
import os

# Enable MPS fallback for unsupported operations
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

from diffusers import CogVideoXImageToVideoPipeline
from diffusers.utils import load_image, export_to_video
from PIL import Image

def main():
    parser = argparse.ArgumentParser(description="Professional Image-to-Video generation using CogVideoX-5b.")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image.")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt to describe the motion.")
    parser.add_argument("--output", type=str, default="output.mp4", help="Path to save the generated video.")
    parser.add_argument("--model", type=str, default="THUDM/CogVideoX-5b-I2V", help="Hugging Face model ID.")
    parser.add_argument("--num_frames", type=int, default=49, help="Number of frames (CogVideoX works best with 49).")
    parser.add_argument("--fps", type=int, default=8, help="Frames per second for the output video.")
    parser.add_argument("--guidance_scale", type=float, default=6.0, help="Guidance scale.")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of denoising steps.")
    
    args = parser.parse_args()

    # Device and Precision selection
    # With 64GB Unified Memory, we use bfloat16 for high quality on Mac Studio
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    
    print(f"Using device: {device} with dtype: {dtype} (Optimized for Mac Studio)")

    # Load the pipeline
    print(f"Loading professional model: {args.model}...")
    
    try:
        # NOTE: Do NOT use .to(device) here if using sequential_cpu_offload
        pipe = CogVideoXImageToVideoPipeline.from_pretrained(
            args.model, 
            torch_dtype=dtype
        )
    except Exception as e:
        print(f"Loading failed: {e}")
        return

    # Performance optimization for Mac Studio
    if device == "mps":
        # Sequential offload is the key for 5b models on Mac.
        # It loads layers to the GPU one at a time.
        pipe.enable_sequential_cpu_offload(device=torch.device("mps"))
        
        # Enable tiling/slicing to handle large latents
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
    elif device == "cuda":
        pipe.enable_model_cpu_offload()

    # Pre-process image
    if not os.path.exists(args.image):
        print(f"Error: Image path '{args.image}' does not exist.")
        return

    image = load_image(args.image).convert("RGB")
    
    # Generate video
    print(f"Generating professional video with CogVideoX...")
    print(f"Prompt: '{args.prompt}'")
    
    try:
        # CogVideoX uses a specific prompt/image interface
        video = pipe(
            prompt=args.prompt,
            image=image,
            num_videos_per_prompt=1,
            num_inference_steps=args.num_inference_steps,
            num_frames=args.num_frames,
            guidance_scale=args.guidance_scale,
            generator=torch.manual_seed(42),
        ).frames[0]

        # Save output
        export_to_video(video, args.output, fps=args.fps)
        print(f"Professional result saved to {args.output}")
    except Exception as e:
        print(f"Generation failed: {e}")

if __name__ == "__main__":
    main()
