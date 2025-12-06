import random
import os
import torch
from diffusers import StableDiffusionXLInpaintPipeline, AutoencoderKL
from PIL import Image, ImageDraw

MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
TRAINING_DIR = "other"

# # Load SDXL only once (outside foo)
# vae = AutoencoderKL.from_pretrained(
#     "madebyollin/sdxl-vae-fp16-fix",
#     torch_dtype=torch.float16
# )

pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
    MODEL_ID,
    # vae=vae,
    torch_dtype=torch.float16,
    variant="fp16"
)

pipe.enable_model_cpu_offload()
pipe.enable_vae_tiling()
pipe.load_lora_weights(TRAINING_DIR)  # your LoRA directory


def resize_to_multiple_of_8(img):
    w, h = img.size
    return img.resize(((w // 8) * 8, (h // 8) * 8), Image.LANCZOS)


def create_circular_mask(size, radius_ratio=0.35):
    """Creates circular white mask centered in the crop."""
    w, h = size
    radius = int(min(w, h) * radius_ratio)

    mask = Image.new("RGB", (w, h), "black")
    draw = ImageDraw.Draw(mask)

    cx, cy = w // 2, h // 2
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill="white")

    return mask


def generate_in_painted_image(cropped_img):
    """Apply SDXL inpainting to the cropped image."""
    
    # Resize for SDXL
    img_resized = resize_to_multiple_of_8(cropped_img)
    mask = create_circular_mask(img_resized.size)

    # Inpainting
    result = pipe(
        prompt="a small metallic mesh fragment among rice crackers",
        negative_prompt="blurry, low quality, distorted, deformed",
        image=img_resized,
        mask_image=mask,
        num_inference_steps=40,
        guidance_scale=7.5,
        strength=0.95,
        height=img_resized.height,
        width=img_resized.width
    ).images[0]

    # Resize back to cropped size
    return result.resize(cropped_img.size)


# Create output directory if it doesn't exist
output_dir = "inference_outputs"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Load the base image once
base_img = Image.open("training_lora_1/raw/real/image0000320.png")
img_w, img_h = base_img.size

crop_size = 512

# Check size
if img_w < crop_size or img_h < crop_size:
    raise ValueError("Image too small for 512x512 crop.")

# Generate 50 different in painted images
successful_generations = 0
failed_generations = 0

for i in range(50):
    try:
        print(f"Generating image {i+1}/50...")
        
        # Create a copy of the base image for this iteration
        current_img = base_img.copy()
        
        # Random location for each iteration
        left = random.randint(0, img_w - crop_size)
        top = random.randint(0, img_h - crop_size)
        
        right, bottom = left + crop_size, top + crop_size
        crop_box = (left, top, right, bottom)
        
        # Crop → process → paste
        crop = current_img.crop(crop_box)
        processed_crop = generate_in_painted_image(crop)
        current_img.paste(processed_crop, crop_box)
        
        # Save with unique filename
        output_filename = f"{output_dir}/output_inpainted_random_crop_{i+1:03d}.png"
        current_img.save(output_filename)
        print(f"✓ Saved: {output_filename}")
        successful_generations += 1
        
    except Exception as e:
        print(f"✗ Error generating image {i+1}: {str(e)}")
        failed_generations += 1
        continue

print(f"✓ Generation complete! {successful_generations} successful, {failed_generations} failed.")

