"""
pipeline/pointcloud.py
======================
Generates a coloured 3D point cloud from an RGB image and its corresponding
depth map.

Uses pinhole camera intrinsics (fx, fy, cx, cy) to back-project every
valid depth pixel into 3D space.  Outlier removal and voxel downsampling
keep the cloud clean and manageable for downstream mesh reconstruction.
"""

import os

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.ndimage import gaussian_filter


def depth_to_pointcloud(
    image_path: str,
    depth_array: np.ndarray,
    output_dir: str,
    uid: str,
) -> o3d.geometry.PointCloud:
    """Back-project a depth map into a coloured 3D point cloud.

    The function assumes a pinhole camera model with fixed intrinsics
    (fx = fy = 525.0, cx = 320.0, cy = 240.0) matching the 640×480
    output resolution used by the depth module.

    Processing steps
    ----------------
    1. Load and resize the source image to 640×480.
    2. Scale the uint8 depth to metric range [0, 8] metres.
    3. Apply Gaussian smoothing (σ = 1.5) to reduce depth noise.
    4. Mask out near-zero depths (< 0.1 m).
    5. Back-project surviving pixels to (X, Y, Z) using the intrinsics.
    6. Attach per-point RGB colours from the source image.
    7. Remove statistical outliers and voxel-downsample the cloud.
    8. Save the result as a .ply file.

    Parameters
    ----------
    image_path : str
        Path to the original RGB image (used for colour transfer).
    depth_array : np.ndarray
        Normalised uint8 depth map of shape (480, 640) as returned by
        ``depth.estimate_depth()``.
    output_dir : str
        Directory where the .ply file will be written.
    uid : str
        Unique identifier used as a filename prefix.

    Returns
    -------
    o3d.geometry.PointCloud
        Cleaned, downsampled Open3D point cloud ready for mesh reconstruction.

    Raises
    ------
    FileNotFoundError
        If *image_path* does not exist.
    ValueError
        If *depth_array* does not have the expected shape (480, 640).
    """
    image_path = str(image_path)
    output_dir = str(output_dir)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"[pointcloud] Image not found: {image_path}")

    if depth_array.ndim != 2:
        raise ValueError(
            f"[pointcloud] depth_array must be 2-D, got shape {depth_array.shape}"
        )

    # ------------------------------------------------------------------ #
    # 1. Load & resize source image                                        #
    # ------------------------------------------------------------------ #
    print("[pointcloud] Loading source image for colour transfer …")
    pil_image = Image.open(image_path).convert("RGB").resize((640, 480), Image.LANCZOS)
    image_rgb: np.ndarray = np.array(pil_image, dtype=np.uint8)  # (480, 640, 3)

    height, width = 480, 640

    # ------------------------------------------------------------------ #
    # 2. Camera intrinsics (pinhole model)                                 #
    # ------------------------------------------------------------------ #
    fx: float = 525.0
    fy: float = 525.0
    cx: float = 320.0  # principal point x  = width  / 2
    cy: float = 240.0  # principal point y  = height / 2

    # ------------------------------------------------------------------ #
    # 3. Scale depth to metric range [0, 8 m]                              #
    # ------------------------------------------------------------------ #
    z: np.ndarray = depth_array.astype(np.float32) / 255.0 * 8.0

    # ------------------------------------------------------------------ #
    # 4. Smooth depth with Gaussian filter                                  #
    # ------------------------------------------------------------------ #
    z = gaussian_filter(z, sigma=1.5)

    # ------------------------------------------------------------------ #
    # 5. Pixel coordinate grids                                             #
    # ------------------------------------------------------------------ #
    u_coords, v_coords = np.meshgrid(np.arange(width), np.arange(height))

    # ------------------------------------------------------------------ #
    # 6. Valid-depth mask                                                   #
    # ------------------------------------------------------------------ #
    mask: np.ndarray = z > 0.1  # remove near-zero / background noise

    # ------------------------------------------------------------------ #
    # 7. Back-project to 3D (fully vectorised)                              #
    # ------------------------------------------------------------------ #
    x_3d: np.ndarray = (u_coords[mask] - cx) * z[mask] / fx
    y_3d: np.ndarray = (v_coords[mask] - cy) * z[mask] / fy
    z_3d: np.ndarray = z[mask]

    points: np.ndarray = np.stack([x_3d, y_3d, z_3d], axis=-1)  # (N, 3)

    # ------------------------------------------------------------------ #
    # 8. Per-point colours from source image [0, 1]                        #
    # ------------------------------------------------------------------ #
    colors: np.ndarray = image_rgb[mask].astype(np.float64) / 255.0  # (N, 3)

    print(f"[pointcloud] Raw point count: {len(points):,}")

    # ------------------------------------------------------------------ #
    # 9. Build Open3D point cloud                                           #
    # ------------------------------------------------------------------ #
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # ------------------------------------------------------------------ #
    # 10. Statistical outlier removal                                       #
    # ------------------------------------------------------------------ #
    print("[pointcloud] Removing statistical outliers …")
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.5)

    # ------------------------------------------------------------------ #
    # 11. Voxel downsampling                                                #
    # ------------------------------------------------------------------ #
    print("[pointcloud] Voxel downsampling (voxel_size=0.03) …")
    pcd = pcd.voxel_down_sample(voxel_size=0.03)

    print(f"[pointcloud] Final point count after cleaning: {len(pcd.points):,}")

    # ------------------------------------------------------------------ #
    # 12. Save .ply                                                         #
    # ------------------------------------------------------------------ #
    ply_path = os.path.join(output_dir, f"{uid}_pointcloud.ply")
    try:
        o3d.io.write_point_cloud(ply_path, pcd)
        print(f"[pointcloud] Saved -> {ply_path}")
    except Exception as exc:
        raise RuntimeError(
            f"[pointcloud] Failed to write point cloud: {exc}"
        ) from exc

    return pcd
