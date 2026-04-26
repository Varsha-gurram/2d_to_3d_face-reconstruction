"""
pipeline/mesh.py
================
Reconstructs a watertight 3D mesh from a coloured point cloud using
Open3D's screened Poisson surface reconstruction, then exports the
result as both a binary `.glb` (glTF 2.0) and a `.obj` file.

The colour of each mesh vertex is determined by nearest-neighbour
lookup into the original point cloud — this preserves per-pixel colour
fidelity that Poisson reconstruction alone does not provide.
"""

import os
from typing import Tuple

import numpy as np
import open3d as o3d
import trimesh


def pointcloud_to_glb(
    pcd: o3d.geometry.PointCloud,
    output_dir: str,
    uid: str,
) -> Tuple[str, str]:
    """Reconstruct a coloured mesh from a point cloud and export to GLB + OBJ.

    Pipeline
    --------
    A. Estimate & orient surface normals on the point cloud.
    B. Run screened Poisson surface reconstruction (depth=10).
    C. Prune low-density vertices (bottom 5 %) — removes floaters.
    D. Simplify with quadric decimation (target 100 000 faces).
    E. Recompute vertex normals after simplification.
    F. Transfer point-cloud colours to mesh vertices via KD-tree lookup.
    G. Export as binary GLB using *trimesh*.
    H. Export as OBJ for compatibility.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Cleaned, downsampled point cloud as returned by
        ``pointcloud.depth_to_pointcloud()``.
    output_dir : str
        Directory where output files will be written.
    uid : str
        Unique identifier used as a filename prefix.

    Returns
    -------
    Tuple[str, str]
        ``(glb_path, obj_path)`` — absolute paths to the exported files.

    Raises
    ------
    RuntimeError
        If Poisson reconstruction produces an empty mesh, or if file I/O
        fails.
    """
    output_dir = str(output_dir)

    # ------------------------------------------------------------------ #
    # STEP A — Estimate & orient normals                                    #
    # ------------------------------------------------------------------ #
    print("[mesh] Estimating surface normals …")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.15, max_nn=50)
    )
    pcd.orient_normals_consistent_tangent_plane(100)

    # ------------------------------------------------------------------ #
    # STEP B — Poisson surface reconstruction                               #
    # ------------------------------------------------------------------ #
    print("[mesh] Running Poisson reconstruction (depth=10) …")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=10, scale=1.2
    )

    if len(mesh.vertices) == 0:
        raise RuntimeError(
            "[mesh] Poisson reconstruction produced an empty mesh. "
            "The point cloud may be too sparse or malformed."
        )

    print(
        f"[mesh] Raw mesh — vertices: {len(mesh.vertices):,}, "
        f"triangles: {len(mesh.triangles):,}"
    )

    # ------------------------------------------------------------------ #
    # STEP C — Remove low-density vertices (floaters)                       #
    # ------------------------------------------------------------------ #
    print("[mesh] Pruning low-density vertices (bottom 5 %) …")
    densities_np: np.ndarray = np.asarray(densities)
    threshold: float = float(np.percentile(densities_np, 5))
    vertices_to_remove: np.ndarray = densities_np < threshold
    mesh.remove_vertices_by_mask(vertices_to_remove)

    # ------------------------------------------------------------------ #
    # STEP D — Simplify mesh                                                #
    # ------------------------------------------------------------------ #
    print("[mesh] Simplifying mesh (target 100 000 triangles) …")
    mesh = mesh.simplify_quadric_decimation(100_000)
    print(
        f"[mesh] Simplified mesh — vertices: {len(mesh.vertices):,}, "
        f"triangles: {len(mesh.triangles):,}"
    )

    # ------------------------------------------------------------------ #
    # STEP E — Recompute normals after decimation                           #
    # ------------------------------------------------------------------ #
    mesh.compute_vertex_normals()

    # ------------------------------------------------------------------ #
    # STEP F — Transfer colours from point cloud via KD-tree               #
    # ------------------------------------------------------------------ #
    print("[mesh] Transferring point-cloud colours to mesh vertices …")
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    mesh_vertices: np.ndarray = np.asarray(mesh.vertices)
    pcd_colors: np.ndarray = np.asarray(pcd.colors)

    vertex_colors = []
    for v in mesh_vertices:
        # Nearest-neighbour lookup — one query per vertex (required loop)
        [_, idx, _] = pcd_tree.search_knn_vector_3d(v, 1)
        vertex_colors.append(pcd_colors[idx[0]])

    vertex_colors_arr: np.ndarray = np.array(vertex_colors, dtype=np.float64)
    mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors_arr)

    # ------------------------------------------------------------------ #
    # STEP G — Build trimesh object & export .glb                          #
    # ------------------------------------------------------------------ #
    print("[mesh] Exporting .glb …")
    vertices: np.ndarray = np.asarray(mesh.vertices)
    triangles: np.ndarray = np.asarray(mesh.triangles)
    colors_uint8: np.ndarray = (vertex_colors_arr * 255).astype(np.uint8)
    alpha: np.ndarray = np.full((len(colors_uint8), 1), 255, dtype=np.uint8)
    colors_rgba: np.ndarray = np.concatenate([colors_uint8, alpha], axis=1)

    tm = trimesh.Trimesh(
        vertices=vertices,
        faces=triangles,
        vertex_colors=colors_rgba,
        process=False,  # skip automatic processing to preserve vertex order
    )

    glb_path = os.path.join(output_dir, f"{uid}_model.glb")
    try:
        tm.export(glb_path)
        print(f"[mesh] GLB saved -> {glb_path}")
    except Exception as exc:
        raise RuntimeError(f"[mesh] Failed to export GLB: {exc}") from exc

    # ------------------------------------------------------------------ #
    # STEP H — Export .obj for compatibility                                #
    # ------------------------------------------------------------------ #
    print("[mesh] Exporting .obj …")
    obj_path = os.path.join(output_dir, f"{uid}_model.obj")
    try:
        tm.export(obj_path)
        print(f"[mesh] OBJ saved -> {obj_path}")
    except Exception as exc:
        raise RuntimeError(f"[mesh] Failed to export OBJ: {exc}") from exc

    return glb_path, obj_path
