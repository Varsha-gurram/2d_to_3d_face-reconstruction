import os
import cv2
import numpy as np
from PIL import Image

from .depth import estimate_depth, depth_pipe

def estimate_depth_multiview(view_paths: list[str], output_dir: str, uid: str) -> list[np.ndarray]:
    """Phase 3: Depth Estimation Upgrade
    Run depth estimation on all views and attempt rough scale alignment.
    For simplicity in this pipeline, we will run the monocular depth on each and
    normalize them similarly. In a robust system, we would match features or use
    epipolar geometry to strictly scale-align them.
    """
    print(f"[depth_multiview] Processing {len(view_paths)} views...")
    depth_maps = []
    
    for i, vp in enumerate(view_paths):
        # We reuse the original depth estimator
        # But we don't save raw/color for all 6 by default to save I/O unless needed,
        # here we'll just run inference directly.
        image = Image.open(vp).convert("RGB")
        image = image.resize((640, 480), Image.LANCZOS)
        
        result = depth_pipe(image)
        raw_depth = result.get("depth")
        
        depth_float = np.array(raw_depth, dtype=np.float32)
        
        # Normalize to uint8
        depth_uint8 = cv2.normalize(depth_float, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth_uint8 = cv2.bilateralFilter(depth_uint8, d=9, sigmaColor=75, sigmaSpace=75)
        
        depth_maps.append(depth_uint8)
        
        # Save out for debugging/TSDF input
        raw_path = os.path.join(output_dir, f"{uid}_view_{i}_depth.png")
        cv2.imwrite(raw_path, depth_uint8)
        
    print("[depth_multiview] Finished depth estimation for all views.")
    return depth_maps
