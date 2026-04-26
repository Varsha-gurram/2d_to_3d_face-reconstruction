"""
main.py
=======
FastAPI entry-point for the 2D-to-3D converter service.

Endpoints
---------
POST /convert          Full pipeline: depth -> point cloud -> mesh -> GLB
POST /preview-depth    Quick depth-only preview (~1 s on GPU)
GET  /health           Service health check with GPU info

Static files under /static are served directly from the `outputs/` directory,
so all generated assets (depth maps, .glb, .ply …) are immediately accessible
via URL after processing.

Usage
-----
    python main.py
    # or
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import shutil
import uuid
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from pipeline import anaglyph as anaglyph_module
from pipeline import depth as depth_module
from pipeline import mesh as mesh_module
from pipeline import pointcloud as pointcloud_module

# New pipeline modules
from pipeline import preprocess
from pipeline import multiview
from pipeline import depth_multiview
from pipeline import tsdf
from pipeline import texture

import asyncio
from concurrent.futures import ThreadPoolExecutor

# Job Queue
jobs = {}
executor = ThreadPoolExecutor(max_workers=1)


# ---------------------------------------------------------------------------
# Application setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="2D to 3D Converter API",
    description=(
        "Converts a single 2D image into a high-quality 3D .glb file "
        "with full colour texture using Depth-Anything-V2 and Poisson "
        "surface reconstruction."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS — allow all origins so any frontend can consume this API
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Outputs directory & static file mount
# ---------------------------------------------------------------------------
OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(OUTPUTS_DIR)), name="static")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _generate_uid() -> str:
    """Return the first 8 characters of a random UUID4."""
    return str(uuid.uuid4())[:8]


def _save_upload(upload: UploadFile, dest: Path) -> None:
    """Persist an uploaded file to *dest* on disk.

    Parameters
    ----------
    upload : UploadFile
        The FastAPI upload object.
    dest : Path
        Full destination path (including filename).
    """
    try:
        with dest.open("wb") as fh:
            shutil.copyfileobj(upload.file, fh)
    except Exception as exc:
        raise RuntimeError(f"Failed to save uploaded file to {dest}: {exc}") from exc
    finally:
        upload.file.close()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, summary="Serve UI")
async def read_root():
    """Serves the beautiful interactive frontend."""
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/convert", summary="Full 2D -> 3D pipeline")
async def convert(file: UploadFile = File(...)):
    """Run the complete 2D-to-3D conversion pipeline on an uploaded image.

    Steps executed
    --------------
    1. Validate MIME type (must start with ``image/``).
    2. Save the upload to ``outputs/{uid}_input.jpg``.
    3. Estimate depth with Depth-Anything-V2 (GPU accelerated).
    4. Build a coloured 3D point cloud.
    5. Reconstruct a mesh via Poisson surface reconstruction.
    6. Export the mesh as ``.glb`` (primary) and ``.obj`` (compatibility).
    7. Generate a red-cyan anaglyph preview image.

    Parameters
    ----------
    file : UploadFile
        The image to convert (JPEG, PNG, WEBP …).

    Returns
    -------
    dict
        JSON object containing the ``uid`` and ``/static/…`` URLs for all
        generated assets.

    Raises
    ------
    HTTPException 400
        If the uploaded file is not an image.
    HTTPException 500
        On any internal pipeline error (detail contains the exception message).
    """
    # Validate MIME type
    if not (file.content_type and file.content_type.startswith("image/")):
        raise HTTPException(
            status_code=400,
            detail=f"Only image files accepted (got content_type={file.content_type!r}).",
        )

    uid = _generate_uid()
    input_path = OUTPUTS_DIR / f"{uid}_input.jpg"

    try:
        # ------------------------------------------------------------------ #
        # Save uploaded image                                                  #
        # ------------------------------------------------------------------ #
        _save_upload(file, input_path)
        print(f"\n{'='*60}")
        print(f"[convert] New request — uid={uid}")
        print(f"[convert] Input saved -> {input_path}")

        # ------------------------------------------------------------------ #
        # [1/4] Depth estimation                                               #
        # ------------------------------------------------------------------ #
        print("[1/4] Running depth estimation on GPU …")
        depth_uint8 = depth_module.estimate_depth(
            image_path=str(input_path),
            output_dir=str(OUTPUTS_DIR),
            uid=uid,
        )

        # ------------------------------------------------------------------ #
        # [2/4] Point cloud generation                                         #
        # ------------------------------------------------------------------ #
        print("[2/4] Generating point cloud …")
        pcd = pointcloud_module.depth_to_pointcloud(
            image_path=str(input_path),
            depth_array=depth_uint8,
            output_dir=str(OUTPUTS_DIR),
            uid=uid,
        )

        # ------------------------------------------------------------------ #
        # [3/4] Mesh reconstruction                                            #
        # ------------------------------------------------------------------ #
        print("[3/4] Reconstructing 3D mesh (Poisson depth=10) …")
        glb_path, obj_path = mesh_module.pointcloud_to_glb(
            pcd=pcd,
            output_dir=str(OUTPUTS_DIR),
            uid=uid,
        )

        # ------------------------------------------------------------------ #
        # [4/4] Anaglyph generation                                            #
        # ------------------------------------------------------------------ #
        print("[4/4] Generating anaglyph 3D preview …")
        depth_raw_path = str(OUTPUTS_DIR / f"{uid}_depth_raw.png")
        anaglyph_path = anaglyph_module.create_anaglyph(
            image_path=str(input_path),
            depth_raw_path=depth_raw_path,
            output_dir=str(OUTPUTS_DIR),
            uid=uid,
        )

        print(f"[convert] Pipeline complete for uid={uid}\n{'='*60}\n")

        return {
            "uid": uid,
            "input_url":        f"/static/{uid}_input.jpg",
            "depth_raw_url":    f"/static/{uid}_depth_raw.png",
            "depth_color_url":  f"/static/{uid}_depth_color.png",
            "model_glb_url":    f"/static/{uid}_model.glb",
            "model_obj_url":    f"/static/{uid}_model.obj",
            "anaglyph_url":     f"/static/{uid}_anaglyph.png",
            "pointcloud_url":   f"/static/{uid}_pointcloud.ply",
        }

    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"[convert] ERROR for uid={uid}: {exc}")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/preview-depth", summary="Fast depth preview (~1 s on GPU)")
async def preview_depth(file: UploadFile = File(...)):
    """Estimate depth only — no point cloud or mesh reconstruction.

    Designed for fast interactive previews.  On an NVIDIA GPU this endpoint
    typically returns within 1–2 seconds.

    Parameters
    ----------
    file : UploadFile
        The image to process.

    Returns
    -------
    dict
        JSON with ``uid`` and ``depth_color_url`` for the false-colour depth
        map.

    Raises
    ------
    HTTPException 400
        If the uploaded file is not an image.
    HTTPException 500
        On any internal error.
    """
    if not (file.content_type and file.content_type.startswith("image/")):
        raise HTTPException(
            status_code=400,
            detail=f"Only image files accepted (got content_type={file.content_type!r}).",
        )

    uid = _generate_uid()
    input_path = OUTPUTS_DIR / f"{uid}_input.jpg"

    try:
        _save_upload(file, input_path)
        print(f"[preview-depth] uid={uid} — running depth only …")

        depth_module.estimate_depth(
            image_path=str(input_path),
            output_dir=str(OUTPUTS_DIR),
            uid=uid,
        )

        return {
            "uid": uid,
            "depth_color_url": f"/static/{uid}_depth_color.png",
        }

    except HTTPException:
        raise
    except Exception as exc:
        print(f"[preview-depth] ERROR for uid={uid}: {exc}")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/health", summary="Service health check")
async def health():
    """Return service health status and GPU information.

    Returns
    -------
    dict
        ``status``, ``gpu`` (bool) and ``gpu_name`` (str) fields.
    """
    gpu_available: bool = torch.cuda.is_available()
    gpu_name: str = (
        torch.cuda.get_device_name(0) if gpu_available else "CPU"
    )
    return {
        "status": "ok",
        "gpu": gpu_available,
        "gpu_name": gpu_name,
    }


@app.post("/reconstruct", summary="V2 Async 2D -> 3D Pipeline")
async def reconstruct_v2(file: UploadFile = File(...)):
    """Phase 6: Async Job Queue
    Takes an image, returns a job_id immediately.
    """
    if not (file.content_type and file.content_type.startswith("image/")):
        raise HTTPException(status_code=400, detail="Only image files accepted.")
    
    uid = _generate_uid()
    input_path = OUTPUTS_DIR / f"{uid}_raw_input.jpg"
    _save_upload(file, input_path)
    
    jobs[uid] = {"status": "processing", "progress": 0}
    
    # Run the background task
    asyncio.get_running_loop().run_in_executor(
        executor, run_pipeline_v2, uid, str(input_path)
    )
    
    return {"job_id": uid, "status": "processing", "check_url": f"/result/{uid}"}

def run_pipeline_v2(uid: str, input_path: str):
    """The complete upgraded pipeline."""
    try:
        # Phase 1: Preprocess
        jobs[uid]["progress"] = 10
        prep_path = os.path.join(str(OUTPUTS_DIR), f"{uid}_preprocessed.png")
        preprocess.preprocess_image(input_path, prep_path)
        
        # Phase 2: Multi-View Generation
        jobs[uid]["progress"] = 30
        view_paths = multiview.generate_multiview(prep_path, str(OUTPUTS_DIR), uid)
        
        # Phase 3: Depth Estimation
        jobs[uid]["progress"] = 50
        depth_maps = depth_multiview.estimate_depth_multiview(view_paths, str(OUTPUTS_DIR), uid)
        
        # Phase 4: TSDF Volumetric Fusion
        jobs[uid]["progress"] = 70
        mesh_o3d = tsdf.reconstruct_tsdf(view_paths, depth_maps, str(OUTPUTS_DIR), uid)
        
        # Phase 5: UV Texturing
        jobs[uid]["progress"] = 90
        glb_path, obj_path = texture.texture_mesh(mesh_o3d, str(OUTPUTS_DIR), uid)
        
        jobs[uid]["status"] = "completed"
        jobs[uid]["progress"] = 100
        jobs[uid]["results"] = {
            "model_glb_url": f"/static/{os.path.basename(glb_path)}",
            "model_obj_url": f"/static/{os.path.basename(obj_path)}"
        }
        
    except Exception as exc:
        print(f"[pipeline_v2] ERROR for uid={uid}: {exc}")
        jobs[uid]["status"] = "failed"
        jobs[uid]["error"] = str(exc)

@app.get("/result/{job_id}", summary="Check status of async reconstruction")
async def get_result(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
