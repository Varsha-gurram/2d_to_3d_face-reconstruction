"""
pipeline/depth.py
=================
Depth estimation module using Depth-Anything-V2-Large.

The model is loaded ONCE at import time on the available device (GPU/CPU)
so that subsequent requests pay no model-loading overhead.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import pipeline as hf_pipeline

# ---------------------------------------------------------------------------
# Device selection — GPU (device index 0) or CPU (-1 for HF pipelines)
# ---------------------------------------------------------------------------
DEVICE: int = 0 if torch.cuda.is_available() else -1

_device_label = f"CUDA GPU (device {DEVICE})" if DEVICE >= 0 else "CPU"
print(f"[depth.py] Loading Depth-Anything-V2-Large on {_device_label} …")

# ---------------------------------------------------------------------------
# Load model ONCE at module level
# ---------------------------------------------------------------------------
depth_pipe = hf_pipeline(
    task="depth-estimation",
    model="depth-anything/Depth-Anything-V2-Large-hf",
    device=DEVICE,
)

print("[depth.py] Depth model loaded and ready.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def estimate_depth(
    image_path: str,
    output_dir: str,
    uid: str,
) -> np.ndarray:
    """Estimate a dense depth map from a single RGB image.

    The input image is resized to 640×480 before inference.  The resulting
    depth map is bilateral-filtered to smooth homogeneous regions while
    preserving depth edges, then normalised to uint8 [0, 255].

    Two output images are written to *output_dir*:
    - ``{uid}_depth_raw.png``   — grayscale depth (single channel, uint8)
    - ``{uid}_depth_color.png`` — false-colour depth (COLORMAP_INFERNO)

    Parameters
    ----------
    image_path : str
        Absolute or relative path to the source RGB image.
    output_dir : str
        Directory where output depth images will be written.
    uid : str
        Short unique identifier that prefixes every output filename.

    Returns
    -------
    np.ndarray
        Normalised depth map as a 2-D uint8 array of shape (480, 640).

    Raises
    ------
    FileNotFoundError
        If *image_path* does not exist.
    RuntimeError
        If the depth pipeline returns an unexpected result structure.
    """
    image_path = str(image_path)
    output_dir = str(output_dir)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"[depth] Image not found: {image_path}")

    # ------------------------------------------------------------------ #
    # 1. Load & pre-process image                                          #
    # ------------------------------------------------------------------ #
    print(f"[depth] Opening image: {image_path}")
    image = Image.open(image_path).convert("RGB")
    image = image.resize((640, 480), Image.LANCZOS)

    # ------------------------------------------------------------------ #
    # 2. Run depth estimation (no gradient tracking needed)                #
    # ------------------------------------------------------------------ #
    print("[depth] Running depth estimation …")
    with torch.no_grad():
        result = depth_pipe(image)

    raw_depth = result.get("depth")
    if raw_depth is None:
        raise RuntimeError(
            "[depth] Pipeline did not return a 'depth' key. "
            f"Keys present: {list(result.keys())}"
        )

    # The HF depth-estimation pipeline returns a PIL Image for the depth
    # field when using standard models.
    if isinstance(raw_depth, Image.Image):
        depth_float = np.array(raw_depth, dtype=np.float32)
    else:
        depth_float = np.array(raw_depth, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # 3. Normalise to uint8 [0, 255]                                       #
    # ------------------------------------------------------------------ #
    depth_uint8 = cv2.normalize(
        depth_float, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
    )

    # ------------------------------------------------------------------ #
    # 4. Bilateral filter — smooth while preserving edges                  #
    # ------------------------------------------------------------------ #
    depth_uint8 = cv2.bilateralFilter(depth_uint8, d=9, sigmaColor=75, sigmaSpace=75)

    # ------------------------------------------------------------------ #
    # 5. Save raw grayscale depth                                          #
    # ------------------------------------------------------------------ #
    raw_path = os.path.join(output_dir, f"{uid}_depth_raw.png")
    try:
        cv2.imwrite(raw_path, depth_uint8)
        print(f"[depth] Raw depth saved -> {raw_path}")
    except Exception as exc:
        raise RuntimeError(f"[depth] Failed to save raw depth image: {exc}") from exc

    # ------------------------------------------------------------------ #
    # 6. False-colour depth map (Inferno palette)                          #
    # ------------------------------------------------------------------ #
    depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
    color_path = os.path.join(output_dir, f"{uid}_depth_color.png")
    try:
        cv2.imwrite(color_path, depth_color)
        print(f"[depth] Colourised depth saved -> {color_path}")
    except Exception as exc:
        raise RuntimeError(
            f"[depth] Failed to save colourised depth image: {exc}"
        ) from exc

    return depth_uint8
