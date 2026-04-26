"""
pipeline/anaglyph.py
====================
Generates a red-cyan anaglyph image that produces a stereoscopic 3D
effect when viewed through red-left / cyan-right anaglyph glasses.

The depth map drives a horizontal pixel-shift on the right-eye view:
deeper pixels are shifted further right, simulating binocular parallax.
"""

import os

import cv2
import numpy as np


def create_anaglyph(
    image_path: str,
    depth_raw_path: str,
    output_dir: str,
    uid: str,
) -> str:
    """Create a red-cyan anaglyph 3D image from an RGB image and its depth map.

    Algorithm
    ---------
    * The **left-eye** view is the original image (no shift).
    * The **right-eye** view is built by shifting each pixel *rightward* by
      an amount proportional to its normalised depth value (0 → no shift,
      255 → 20 px shift).
    * The anaglyph is assembled by combining:
        - Red channel   → left-eye  red channel   (appears to left eye)
        - Green channel → right-eye green channel  (appears to right eye)
        - Blue channel  → right-eye blue channel   (appears to right eye)

    Parameters
    ----------
    image_path : str
        Path to the original RGB image.
    depth_raw_path : str
        Path to the grayscale depth map PNG (uint8, 0–255).
    output_dir : str
        Directory where the anaglyph image will be saved.
    uid : str
        Unique identifier used as a filename prefix.

    Returns
    -------
    str
        Absolute path to the saved anaglyph PNG file.

    Raises
    ------
    FileNotFoundError
        If *image_path* or *depth_raw_path* does not exist.
    RuntimeError
        If OpenCV fails to read either file or write the output.
    """
    image_path = str(image_path)
    depth_raw_path = str(depth_raw_path)
    output_dir = str(output_dir)

    # ------------------------------------------------------------------ #
    # Validate inputs                                                       #
    # ------------------------------------------------------------------ #
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"[anaglyph] Image not found: {image_path}")
    if not os.path.exists(depth_raw_path):
        raise FileNotFoundError(f"[anaglyph] Depth map not found: {depth_raw_path}")

    # ------------------------------------------------------------------ #
    # 1. Load & resize source image (BGR, OpenCV default)                   #
    # ------------------------------------------------------------------ #
    image = cv2.imread(image_path)
    if image is None:
        raise RuntimeError(f"[anaglyph] cv2.imread failed for: {image_path}")
    image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_LINEAR)

    # ------------------------------------------------------------------ #
    # 2. Load & resize depth map (grayscale)                                #
    # ------------------------------------------------------------------ #
    depth = cv2.imread(depth_raw_path, cv2.IMREAD_GRAYSCALE)
    if depth is None:
        raise RuntimeError(f"[anaglyph] cv2.imread failed for: {depth_raw_path}")
    depth = cv2.resize(depth, (640, 480), interpolation=cv2.INTER_NEAREST)

    height, width = 480, 640

    # ------------------------------------------------------------------ #
    # 3. Compute per-pixel horizontal shift map                             #
    # ------------------------------------------------------------------ #
    # shift ∈ [0, 20] pixels — maximum 20 px gives a strong 3D effect
    shift: np.ndarray = (depth / 255.0 * 20).astype(np.int32)

    # ------------------------------------------------------------------ #
    # 4. Left eye = the original image (no shift)                           #
    # ------------------------------------------------------------------ #
    left: np.ndarray = image.copy()

    # ------------------------------------------------------------------ #
    # 5. Right eye — shift each pixel rightward by shift[y, x]             #
    #    Vectorised using advanced indexing:                                #
    #      source x:      x_src ∈ [0, width-1]                             #
    #      destination x: x_dst = min(x_src + shift[y, x_src], width-1)    #
    # ------------------------------------------------------------------ #
    right: np.ndarray = np.zeros_like(image)

    # Build full meshgrid of source pixel coordinates
    x_src, y_src = np.meshgrid(np.arange(width), np.arange(height))  # (480, 640)

    # Compute clamped destination x
    x_dst: np.ndarray = np.clip(x_src + shift, 0, width - 1)

    # Scatter source pixel values to destination positions (last-write wins
    # for overlapping shifts, which is acceptable for the anaglyph effect)
    right[y_src, x_dst] = image[y_src, x_src]

    # ------------------------------------------------------------------ #
    # 6. Compose anaglyph                                                   #
    #    OpenCV uses BGR order:  channel 0=Blue, 1=Green, 2=Red            #
    # ------------------------------------------------------------------ #
    anaglyph: np.ndarray = np.zeros_like(image)
    anaglyph[:, :, 2] = left[:, :, 2]    # Red   channel ← left eye  (Red)
    anaglyph[:, :, 1] = right[:, :, 1]   # Green channel ← right eye (Cyan)
    anaglyph[:, :, 0] = right[:, :, 0]   # Blue  channel ← right eye (Cyan)

    # ------------------------------------------------------------------ #
    # 7. Save anaglyph                                                       #
    # ------------------------------------------------------------------ #
    anaglyph_path = os.path.join(output_dir, f"{uid}_anaglyph.png")
    try:
        cv2.imwrite(anaglyph_path, anaglyph)
        print(f"[anaglyph] Saved -> {anaglyph_path}")
    except Exception as exc:
        raise RuntimeError(f"[anaglyph] Failed to write anaglyph: {exc}") from exc

    return anaglyph_path
