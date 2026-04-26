<div align="center">

![3D Constructor Banner](docs/images/banner.png)

# 3D Constructor — 2D Image → 3D GLB Converter

**Convert any single 2D photo into a fully-textured, renderable 3D `.glb` model**  
using **Depth-Anything-V2** monocular depth estimation and **Poisson surface reconstruction**  
— all locally, no cloud API required.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8%2F12.x-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Open3D](https://img.shields.io/badge/Open3D-0.18%2B-orange)](http://www.open3d.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [How It Works — Pipeline](#-how-it-works--pipeline)
- [Sample Outputs](#-sample-outputs)
- [Requirements](#-requirements)
- [Installation](#-installation)
- [Running the Server](#-running-the-server)
- [API Reference](#-api-reference)
- [Output Files](#-output-files)
- [Usage Examples](#-usage-examples)
- [Project Structure](#-project-structure)
- [Troubleshooting](#-troubleshooting)
- [Tech Stack](#-tech-stack)

---

## 🌟 Overview

**3D Constructor** is a production-ready Python microservice that transforms a single 2D photograph into a rich, interactable 3D model in seconds. It runs entirely on your local GPU — no cloud API key, no subscription, no data leaving your machine.

### ✨ Key Features

| Feature | Detail |
|---|---|
| 🧠 **AI Depth Estimation** | Depth-Anything-V2-Large (state-of-the-art monocular depth) |
| ☁️ **3D Point Cloud** | Coloured back-projection with outlier removal & voxel downsampling |
| 🏗️ **Mesh Reconstruction** | Screened Poisson surface reconstruction via Open3D |
| 📦 **Multi-format Export** | Binary GLB (glTF 2.0) + Wavefront OBJ + PLY point cloud |
| 👓 **Anaglyph Preview** | Red-cyan stereo 3D preview image (no glasses free) |
| ⚡ **GPU Accelerated** | Full CUDA support; ~5–15 s end-to-end on an RTX GPU |
| 🌐 **REST API** | FastAPI with auto-generated Swagger docs at `/docs` |
| 🔄 **CORS Ready** | Drop-in backend for any web / mobile frontend |

---

## 🔄 How It Works — Pipeline

![Pipeline Diagram](docs/images/pipeline_diagram.png)

The conversion runs through **4 sequential stages**, each handled by a dedicated module:

### Stage 1 — Depth Estimation (`pipeline/depth.py`)

The input image is resized to **640×480** and fed to **[Depth-Anything-V2-Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf)**, a Vision Transformer model trained on 595K+ images. The model produces a dense, per-pixel depth map that estimates how far each pixel is from the camera in relative (metric-scaled) space.

Post-processing:
- Bilateral filtering (`d=9, σ=75`) — smooths homogeneous regions while preserving sharp depth edges
- Normalisation to `uint8 [0, 255]`
- Two variants saved: **grayscale raw** + **INFERNO false-colour**

### Stage 2 — Point Cloud Generation (`pipeline/pointcloud.py`)

Using pinhole camera intrinsics (`fx = fy = 525.0, cx = 320, cy = 240`), every valid depth pixel is **back-projected** into metric 3D space `(X, Y, Z)`. Each 3D point is assigned the RGB colour from the source image.

Post-processing:
- Gaussian smoothing (`σ=1.5`) on the depth buffer before back-projection
- Statistical outlier removal (`nb_neighbors=30, std_ratio=1.5`)
- Voxel downsampling (`voxel_size=0.03`) — reduces point count while preserving shape

### Stage 3 — Mesh Reconstruction (`pipeline/mesh.py`)

The clean point cloud is fed into **Open3D's Screened Poisson Surface Reconstruction** (`depth=10, scale=1.2`) to produce a watertight triangle mesh. Post-reconstruction steps:

1. Prune low-density vertices (bottom 5 th percentile) — removes boundary floaters
2. Quadric mesh decimation to ≤ 100 000 triangles
3. KD-tree colour transfer — each mesh vertex inherits colour from its nearest point-cloud neighbour
4. Export as **binary GLB** (glTF 2.0) via `trimesh` + **OBJ** for compatibility

### Stage 4 — Anaglyph Generation (`pipeline/anaglyph.py`)

A **red-cyan stereo anaglyph** is synthesised using depth-driven horizontal pixel shifts:
- **Left eye** = original image (no shift)
- **Right eye** = image shifted rightward by `depth/255 × 20 px` per pixel
- Final composite: `Red ← left.R`, `Green+Blue ← right.GB`

---

## 🖼️ Sample Outputs

### Depth Estimation

> Raw 2D input → AI-generated dense depth map

![Depth Estimation](docs/images/depth_estimation.png)

---

### 3D Point Cloud

> Millions of RGB-coloured points back-projected into 3D space

![Point Cloud](docs/images/pointcloud.png)

---

### 3D Mesh Export (GLB / OBJ)

> Poisson-reconstructed textured mesh ready for any 3D viewer

![Mesh Export](docs/images/mesh_export.png)

---

### Anaglyph 3D Preview

> Red-cyan stereo preview — wear red-left / cyan-right glasses for 3D effect

![Anaglyph](docs/images/anaglyph.png)

---

## 💻 Requirements

| Requirement | Version |
|---|---|
| Python | **3.10** or newer |
| NVIDIA GPU | Any CUDA-capable card (RTX series recommended) |
| CUDA Toolkit | **11.8** or **12.x** |
| VRAM | ≥ **6 GB** recommended (8 GB+ for high-res images) |
| RAM | ≥ 16 GB system RAM |
| Disk | ~2 GB for model cache (downloaded on first run) |

> **CPU-only mode**: The server will run on CPU if no CUDA GPU is detected, but depth inference will be significantly slower (~30–60 s per image).

---

## ⚙️ Installation

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/3D_Constructor.git
cd 3D_Constructor/2d_to_3d
```

### Step 2 — Install PyTorch with CUDA support

Visit [pytorch.org/get-started](https://pytorch.org/get-started/locally/) to select the right command for your CUDA version.

**For CUDA 12.1:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**For CUDA 11.8:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Step 3 — Install project dependencies

```bash
pip install -r requirements.txt
```

**Dependencies installed:**

| Package | Version | Purpose |
|---|---|---|
| `torch` | ≥ 2.1.0 | Deep learning inference |
| `torchvision` | ≥ 0.16.0 | Image transforms |
| `transformers` | ≥ 4.40.0 | Depth-Anything-V2 model |
| `open3d` | ≥ 0.18.0 | Point cloud & Poisson mesh |
| `trimesh` | ≥ 4.0.0 | GLB / OBJ export |
| `fastapi` | ≥ 0.110.0 | REST API server |
| `uvicorn` | ≥ 0.27.0 | ASGI server |
| `opencv-python` | ≥ 4.9.0 | Image processing |
| `Pillow` | ≥ 10.0.0 | Image I/O |
| `numpy` | ≥ 1.26.0 | Numerical operations |
| `scipy` | ≥ 1.12.0 | Gaussian filtering |

> **Note about Open3D:** `open3d` ships its own compiled C++ binaries. If `pip install open3d` fails, try `pip install open3d --pre` or visit the [official wheel index](http://www.open3d.org/docs/release/getting_started.html).

---

## 🚀 Running the Server

```bash
python main.py
```

**Or with uvicorn directly (supports hot-reload during development):**
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

On first run, the server will automatically download **Depth-Anything-V2-Large** from Hugging Face (~1.3 GB). This is a one-time operation; subsequent runs load the cached model instantly.

![Server Startup](docs/images/server_startup.png)

**Server startup sequence:**
1. 🧠 Loads `Depth-Anything-V2-Large` onto GPU (or CPU)
2. 📁 Auto-creates the `outputs/` directory
3. 🌐 Starts listening on `http://0.0.0.0:8000`
4. ✅ API is ready to accept requests

---

## 📡 API Reference

Interactive **Swagger UI** docs are auto-generated at: **`http://localhost:8000/docs`**

![Swagger UI](docs/images/swagger_ui.png)

### `POST /convert` — Full Pipeline

Runs the complete 4-stage pipeline and returns URLs for all generated assets.

```http
POST http://localhost:8000/convert
Content-Type: multipart/form-data

file: <image file>
```

**Response:**
```json
{
  "uid": "a1b2c3d4",
  "input_url":       "/static/a1b2c3d4_input.jpg",
  "depth_raw_url":   "/static/a1b2c3d4_depth_raw.png",
  "depth_color_url": "/static/a1b2c3d4_depth_color.png",
  "model_glb_url":   "/static/a1b2c3d4_model.glb",
  "model_obj_url":   "/static/a1b2c3d4_model.obj",
  "anaglyph_url":    "/static/a1b2c3d4_anaglyph.png",
  "pointcloud_url":  "/static/a1b2c3d4_pointcloud.ply"
}
```

**Typical processing time (RTX 3080):** ~10–15 seconds

---

### `POST /preview-depth` — Fast Depth Preview

Runs **depth estimation only** — skips point cloud, mesh, and anaglyph. Returns the false-colour depth map in ~1–2 seconds on GPU.

```http
POST http://localhost:8000/preview-depth
Content-Type: multipart/form-data

file: <image file>
```

**Response:**
```json
{
  "uid": "e5f6g7h8",
  "depth_color_url": "/static/e5f6g7h8_depth_color.png"
}
```

---

### `GET /health` — Health Check

Returns the current service status and active GPU information.

```http
GET http://localhost:8000/health
```

**Response:**
```json
{
  "status": "ok",
  "gpu": true,
  "gpu_name": "NVIDIA GeForce RTX 3080"
}
```

---

### Error Codes

| Code | Meaning |
|---|---|
| `400 Bad Request` | Uploaded file is not an image (wrong MIME type) |
| `500 Internal Server Error` | Pipeline failed — check `detail` field for the exception message |

---

## 📂 Output Files

For each request a unique `{uid}` (8-character hex string) is generated.
All files are served statically under `/static/`.

| File | URL Path | Description |
|---|---|---|
| Input image | `/static/{uid}_input.jpg` | Your original uploaded image (saved copy) |
| Raw depth map | `/static/{uid}_depth_raw.png` | Grayscale depth (uint8, 0–255) |
| Colour depth map | `/static/{uid}_depth_color.png` | COLORMAP_INFERNO false-colour depth |
| 3D model GLB | `/static/{uid}_model.glb` | Binary glTF 2.0 — open in any 3D viewer |
| 3D model OBJ | `/static/{uid}_model.obj` | Wavefront OBJ for maximum compatibility |
| Anaglyph | `/static/{uid}_anaglyph.png` | Red-cyan stereo 3D preview image |
| Point cloud | `/static/{uid}_pointcloud.ply` | Coloured 3D point cloud (Open3D PLY) |

All outputs persist in the `outputs/` directory between requests.

---

## 🛠️ Usage Examples

### Using `curl`

**Full conversion:**
```bash
curl -X POST http://localhost:8000/convert \
     -F "file=@/path/to/your/photo.jpg" \
     | python -m json.tool
```

**Quick depth preview:**
```bash
curl -X POST http://localhost:8000/preview-depth \
     -F "file=@/path/to/your/photo.jpg" \
     | python -m json.tool
```

**Health check:**
```bash
curl http://localhost:8000/health
```

### Using Python `requests`

```python
import requests

# Full 3D conversion
with open("photo.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/convert",
        files={"file": ("photo.jpg", f, "image/jpeg")}
    )

data = response.json()
print(f"UID: {data['uid']}")
print(f"GLB model: http://localhost:8000{data['model_glb_url']}")
print(f"Depth map: http://localhost:8000{data['depth_color_url']}")
```

### Viewing the 3D Model (`.glb`)

Download the `.glb` file and open it in any of these viewers:

| Viewer | How to Open |
|---|---|
| 🌐 [three.js editor](https://threejs.org/editor/) | Drag & drop `.glb` — runs in your browser, no install |
| 🪟 Windows 3D Viewer | Right-click `.glb` → Open with → 3D Viewer |
| 🎨 Blender | `File → Import → glTF 2.0 (.glb/.gltf)` |
| 🥽 WebXR / VR Apps | GLB is the standard format for AR/VR experiences |
| 🔧 Babylon.js Sandbox | [sandbox.babylonjs.com](https://sandbox.babylonjs.com/) — drag & drop |

### Viewing the Point Cloud (`.ply`)

```python
import open3d as o3d

pcd = o3d.io.read_point_cloud("outputs/a1b2c3d4_pointcloud.ply")
o3d.visualization.draw_geometries([pcd])
```

---

## 📁 Project Structure

```
2d_to_3d/
│
├── main.py                  ← FastAPI server (entry point)
│
├── pipeline/                ← Modular conversion stages
│   ├── __init__.py
│   ├── depth.py             ← Depth-Anything-V2 inference (Stage 1)
│   ├── pointcloud.py        ← Back-projection to 3D point cloud (Stage 2)
│   ├── mesh.py              ← Poisson reconstruction + GLB/OBJ export (Stage 3)
│   └── anaglyph.py          ← Red-cyan anaglyph generator (Stage 4)
│
├── outputs/                 ← Auto-created; all generated artefacts live here
│   └── {uid}_*.{png,glb,obj,ply}
│
├── docs/
│   └── images/              ← README illustration assets
│
├── requirements.txt         ← Python dependencies
└── README.md
```

---

## 🐛 Troubleshooting

| Problem | Solution |
|---|---|
| `CUDA out of memory` | Use a smaller input image, or reduce Poisson `depth=10` → `depth=9` in `pipeline/mesh.py` |
| Slow first run (~5 min) | Model download (~1.3 GB) happens only once; subsequent runs use the Hugging Face cache |
| Empty / artefact-heavy mesh | Increase `std_ratio` in `pointcloud.py` (try `2.0`), or raise the density percentile threshold in `mesh.py` from `5` to `10` |
| `open3d` install fails | Try `pip install open3d --pre` or download from the [official wheel index](http://www.open3d.org/docs/release/getting_started.html) |
| Server won't start on port 8000 | Another process is using port 8000; change `port=8000` in the `uvicorn.run()` call in `main.py` |
| `FileNotFoundError` for model | Delete `~/.cache/huggingface/hub/` and restart the server to re-download |
| CPU-only, very slow | Set `os.environ["CUDA_VISIBLE_DEVICES"] = ""` deliberately if you want CPU mode; otherwise ensure CUDA drivers are correctly installed |

---

## 🧰 Tech Stack

| Technology | Role |
|---|---|
| [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) | State-of-the-art monocular depth estimation (Vision Transformer) |
| [Hugging Face Transformers](https://huggingface.co/) | Model loading & inference pipeline |
| [Open3D](http://www.open3d.org/) | Point cloud processing, Poisson mesh reconstruction |
| [trimesh](https://trimsh.org/) | GLB / OBJ export |
| [FastAPI](https://fastapi.tiangolo.com/) | High-performance REST API framework |
| [uvicorn](https://www.uvicorn.org/) | Lightning-fast ASGI server |
| [OpenCV](https://opencv.org/) | Image processing, bilateral filtering, anaglyph composition |
| [PyTorch](https://pytorch.org/) | GPU-accelerated tensor computation |
| [scipy](https://scipy.org/) | Gaussian depth smoothing |

---

<div align="center">

Made with ❤️ using **Depth-Anything-V2** + **Open3D** + **FastAPI**

</div>
