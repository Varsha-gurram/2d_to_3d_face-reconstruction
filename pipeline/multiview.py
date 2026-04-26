import os
from PIL import Image
import torch
from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler

# Global pipeline instance
_pipeline = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        print("[multiview] Loading Zero123++ pipeline...")
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        _pipeline = DiffusionPipeline.from_pretrained(
            "sudo-ai/zero123plus-v1.1", custom_pipeline="sudo-ai/zero123plus-pipeline",
            torch_dtype=dtype
        )
        _pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(
            _pipeline.scheduler.config, timestep_spacing='trailing'
        )
        if torch.cuda.is_available():
            _pipeline.to("cuda")
        print("[multiview] Pipeline loaded.")
    return _pipeline

def generate_multiview(image_path: str, output_dir: str, uid: str) -> list[str]:
    """Phase 2: Multi-View Generation using Zero123++"""
    print(f"[multiview] Generating multi-view for {image_path}")
    pipeline = get_pipeline()
    
    cond_image = Image.open(image_path).convert("RGB")
    
    # Generate the 3x2 grid of views
    # 6 views: 3 columns, 2 rows
    with torch.no_grad():
        steps = 75 if torch.cuda.is_available() else 5
        result_grid = pipeline(cond_image, num_inference_steps=steps).images[0]
        
    # Split the grid into 6 individual images
    width, height = result_grid.size
    view_w = width // 3
    view_h = height // 2
    
    view_paths = []
    
    # The poses for Zero123++ v1.1 are:
    # Row 1: Azimuth 30, 90, 150
    # Row 2: Azimuth 210, 270, 330
    # Elevation is usually around 20-30 degrees
    for row in range(2):
        for col in range(3):
            idx = row * 3 + col
            left = col * view_w
            upper = row * view_h
            right = left + view_w
            lower = upper + view_h
            
            view_img = result_grid.crop((left, upper, right, lower))
            out_path = os.path.join(output_dir, f"{uid}_view_{idx}.png")
            view_img.save(out_path)
            view_paths.append(out_path)
            
    print(f"[multiview] Saved 6 views for uid={uid}")
    return view_paths
