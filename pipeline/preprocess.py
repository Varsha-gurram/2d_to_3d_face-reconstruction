import numpy as np
from PIL import Image
import rembg

def preprocess_image(image_path: str, output_path: str) -> str:
    """Phase 1: Input Preprocessing
    Remove background, crop and pad to square.
    """
    print(f"[preprocess] Loading {image_path}")
    image = Image.open(image_path).convert("RGBA")
    
    print("[preprocess] Removing background...")
    # rembg handles background removal
    image_nobg = rembg.remove(image)
    
    # Get bounding box of non-transparent pixels
    bbox = image_nobg.getbbox()
    if bbox:
        # Crop to bbox
        image_cropped = image_nobg.crop(bbox)
        # Pad to square
        w, h = image_cropped.size
        size = max(w, h)
        
        # Add 5% padding
        pad = int(size * 0.05)
        new_size = size + 2 * pad
        
        new_image = Image.new("RGBA", (new_size, new_size), (255, 255, 255, 0))
        offset_x = (new_size - w) // 2
        offset_y = (new_size - h) // 2
        new_image.paste(image_cropped, (offset_x, offset_y))
        
        # Convert to RGB with white background
        final_image = Image.new("RGB", (new_size, new_size), (255, 255, 255))
        final_image.paste(new_image, mask=new_image.split()[3])
    else:
        final_image = image.convert("RGB")
        
    # Resize to 512x512 as expected by diffusion models
    final_image = final_image.resize((512, 512), Image.LANCZOS)
    final_image.save(output_path)
    print(f"[preprocess] Saved preprocessed image to {output_path}")
    return output_path
