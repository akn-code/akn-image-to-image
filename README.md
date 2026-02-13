# Image-to-Image Generation with Stable Diffusion

This project provides a Python script to generate new images based on an input image and a text prompt using the Hugging Face `diffusers` library and Stable Diffusion.

## Installation
# 1. Install latest Python                 
brew install python@3.12    
  
# 2. Create a fresh environment   
python3.12 -m venv venv_flux2
source venv_flux2/bin/activate  

# 3. Install latest dev version of diffusers
pip install git+https://github.com/huggingface/diffusers.git
pip install transformers accelerate sentencepiece torch torchvision pillow

## Usage

Run the [img2img.py](img2img.py) script with the required arguments. The script automatically detects if you are using an SDXL or SD 1.5 model based on the model ID.

### Examples

**Standard (SD 1.5):**
```bash
python img2img.py --image "input.jpg" --prompt "A watercolor painting of a cat"
```

**High Quality (SDXL):**
```bash
python img2img.py --model "stabilityai/stable-diffusion-xl-base-1.0" --image "input.jpg" --prompt "Highly detailed cinematic photo"
```

**Ultra Fast (SDXL Turbo):**
```bash
python img2img.py --model "stabilityai/sdxl-turbo" --image "input.jpg" --prompt "Cyberpunk city" --strength 0.3 --guidance_scale 1.0
```

### Command-line Arguments

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--image` | **Required**. Path to the input image. | - |
| `--prompt` | **Required**. Text prompt for the generation. | - |
| `--output` | Path to save the generated image. | `output.png` |
| `--strength` | Transformation strength (0.0 to 1.0). Higher = more change. | `0.8` |
| `--guidance_scale` | How much to follow the text prompt. | `7.5` |
| `--model` | Hugging Face model ID. Supports SDXL and SD 1.5. | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| `--size` | Override image size (e.g. 512 or 1024). | Auto (512 or 1024) |

## Video Generation

For users with high-end hardware (like Mac Studio with 64GB+ RAM), we provide advanced video generation scripts.

### 1. Basic Image-to-Video ([img2video.py](img2video.py))
Uses `I2VGen-XL` for quick results with text guidance.
```bash
python img2video.py --image "input.jpg" --prompt "a gentle breeze blowing through trees"
```

### 2. Professional Image-to-Video ([img2video_pro.py](img2video_pro.py))
Uses `CogVideoX-5b-I2V` for cinematic, high-quality motion. Optimized for Mac Studio (MPS + bfloat16).
```bash
python img2video_pro.py --image "input.jpg" --prompt "cinematic drone shot, high detail"
```

## Hardware Support
- **macOS (M1/M2/M3)**: Automatically uses `mps` device.
- **NVIDIA GPU**: Automatically uses `cuda` (requires local CUDA installation).
- **CPU**: Fallback if no GPU is detected (slower).
