import os
import numpy as np
import open3d as o3d
from PIL import Image

def generate_cameras(num_views=6):
    """
    Generate rough camera extrinsic matrices for the Zero123++ views.
    View 0: azimuth 30, elevation 30
    View 1: azimuth 90, elevation 30
    ...
    """
    cameras = []
    # Azimuths for the 6 views (in degrees)
    azimuths = [30, 90, 150, 210, 270, 330]
    elevation = np.radians(30)
    radius = 2.0  # Assumed distance from object
    
    for az in azimuths:
        az_rad = np.radians(az)
        
        # Camera position
        x = radius * np.cos(elevation) * np.sin(az_rad)
        y = radius * np.sin(elevation)
        z = radius * np.cos(elevation) * np.cos(az_rad)
        
        # Look at origin
        eye = np.array([x, y, z])
        target = np.array([0, 0, 0])
        up = np.array([0, 1, 0])
        
        # LookAt matrix
        zaxis = (eye - target)
        zaxis = zaxis / np.linalg.norm(zaxis)
        xaxis = np.cross(up, zaxis)
        xaxis = xaxis / np.linalg.norm(xaxis)
        yaxis = np.cross(zaxis, xaxis)
        
        extrinsic = np.eye(4)
        extrinsic[0, :3] = xaxis
        extrinsic[1, :3] = yaxis
        extrinsic[2, :3] = zaxis
        extrinsic[:3, 3] = -np.array([
            np.dot(xaxis, eye),
            np.dot(yaxis, eye),
            np.dot(zaxis, eye)
        ])
        
        # Open3D expects world-to-camera transform
        cameras.append(extrinsic)
        
    return cameras

def reconstruct_tsdf(view_paths: list[str], depth_maps: list[np.ndarray], output_dir: str, uid: str) -> o3d.geometry.TriangleMesh:
    """Phase 4: Geometry Reconstruction Upgrade via TSDF Volumetric Fusion"""
    print("[tsdf] Initializing ScalableTSDFVolume...")
    
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=0.01,
        sdf_trunc=0.04,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
    )
    
    # Camera intrinsics (matching the depth output size 640x480)
    fx = 525.0
    fy = 525.0
    cx = 320.0
    cy = 240.0
    intrinsic = o3d.camera.PinholeCameraIntrinsic(640, 480, fx, fy, cx, cy)
    
    extrinsics = generate_cameras(len(view_paths))
    
    for i, (vp, depth_uint8, ext) in enumerate(zip(view_paths, depth_maps, extrinsics)):
        # Load RGB image
        color_img = o3d.io.read_image(vp)
        
        # The depth map needs to be float scale for TSDF.
        # We scale uint8 [0,255] to metric range [0, 8m]
        depth_float = depth_uint8.astype(np.float32) / 255.0 * 8.0
        depth_o3d = o3d.geometry.Image(depth_float)
        
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_img, depth_o3d, depth_scale=1.0, depth_trunc=8.0, convert_rgb_to_intensity=False
        )
        
        volume.integrate(rgbd, intrinsic, ext)
        
    print("[tsdf] Extracting mesh from volume...")
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    
    print("[tsdf] Saving intermediate TSDF mesh...")
    mesh_path = os.path.join(output_dir, f"{uid}_tsdf_mesh.ply")
    o3d.io.write_triangle_mesh(mesh_path, mesh)
    
    return mesh
