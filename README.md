# SimOptica

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.4-AC162C.svg)](https://www.vulkan.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)

**SimOptica** is a clean-room, headless-first, multi-view **Vulkan 1.4 physically-based path tracer** built for **embodied AI simulation, robotic manipulation policy evaluation, sim-to-real visual alignment, and high-throughput synthetic data generation**.

SimOptica ships as an embeddable C++20 / Python extension (`import simoptica`) and a pure-Python resident rendering service (`simoptica_service`) with zero GUI/windowing dependencies.

![Synchronized multi-camera robotic tabletop observations rendered by SimOptica](docs/images/multiview_triplet.jpg)

---

## Documentation

| Guide | Topics |
|---|---|
| [Overview & Showcase](docs/index.md) | Multi-camera showcase, PBR materials, glass refraction, AOV breakdown, and 5-pass architecture |
| [Getting Started](docs/getting-started.md) | Linux/Windows requirements, CMake builds (`ENABLE_DLSS=ON/OFF`), quick start, and unit tests |
| [Python API Reference](docs/python-api.md) | `Renderer`, `RendererConfig`, `CameraSpec`, `RenderBudget`, `MaterialSpec`, async tickets, CUDA DLPack, and glTF support matrix |
| [Rendering Pipeline](docs/rendering-pipeline.md) | Explicit 5-pass Compute RayQuery architecture, PBR/clearcoat/volume shading, 40° crease normals, mipmaps, and DLSS-RR history isolation |
| [Resident Renderer Service](docs/renderer-service.md) | Cross-process `simoptica_service` worker/client, shared-memory transport, crash recovery, and loopback security boundary |
| [Configuration & Build](docs/configuration.md) | CMake options, `SIMOPTICA_*` environment variables, pipeline/SPIR-V caches, and packaging layout |

---

## Visual Showcase

| Metallic Specular, Wood Grain & Contact Shadows | Multi-Bounce Glass & Fluid Transmission |
|---|---|
| ![Dual-arm metallic trays and wood-grain tabletop rendered by SimOptica](docs/images/showcase_workstation.jpg) | ![Refractive glass flask and beaker rendered by SimOptica](docs/images/showcase_glass_transmission.jpg) |

![Synthetic PBR materials (matte, gold, clearcoat, Beer-Lambert glass) and G-buffer AOV breakdown](docs/images/showcase_pbr_aovs.jpg)

---

## Key Features

- **Clean-Room Apache-2.0 Core**: Written from scratch in C++20 and Slang with only pinned permissive third-party headers (`volk`, `VMA`, `GLM`, `tinygltf`, `nlohmann/json`, `stb`) verified by SHA-256 in [third_party/VERSIONS.md](third_party/VERSIONS.md).
- **Explicit 5-Pass Compute RayQuery Pipeline**: `SceneSync → PrimaryGBuffer+Guides → DirectLighting → IndirectGI+ExceptionFullTrace → Denoise (DLSS-RR / Passthrough) → PostAndOutput (WB / Tonemap / GPU 256×3 LUT / RGB8)`, plus optional `VK_KHR_ray_tracing_pipeline` indirect path.
- **Physically-Based Materials & Lighting**:
  - GGX metallic-roughness PBR, energy-conserving clearcoat VNDF with `(1 - cc·F_cc)` base-layer attenuation, dielectric transmission/IOR with up to 64 bounces (`max_surface_index`), Beer-Lambert volume attenuation (`attenuation_color` / `attenuation_distance`), decoupled opaque diffuse bounce cap (`max_diffuse_bounces`), `KHR_texture_transform`, GPU mipmaps + `SampleGrad`, and 40° crease-split normal synthesis for glTF meshes lacking `NORMAL`.
  - Soft finite-radius area lights (point/sphere, spot/disk, directional), four distance attenuation modes (0–3), physical sky/ambient environment, and Linear / ACES / Clip / Khronos PBR Neutral / AgX tonemapping.
- **Multi-View Headless Python SDK**:
  - Process-level `BackendRuntime` shared safely across repeated `Renderer` create/destroy lifecycles without Vulkan/NGX teardown crashes.
  - Declarative multi-camera batching (`render_views`, `render_views_into`, async `submit_views` / `collect_into`) with OpenCV camera skew, per-camera 256×3 GPU response LUT, and camera-ID-keyed temporal/DLSS-RR history isolation.
  - Dynamic BLAS refit (`update_mesh_vertices`) and topology-changing BLAS rebuild (`update_mesh_geometry`) with automatic motion-vector handling.
  - All G-buffer AOVs: `hdr`, `base_color`, `diffuse_albedo`, `normal_roughness`, `material`, `irradiance`, `motion`, `depth`.
- **Optional CUDA–Vulkan Zero-Copy Interop & Resident Service**:
  - Direct CUDA DLPack export (`export_cuda_view`) synchronized via Vulkan–CUDA external timeline semaphores (`-DENABLE_CUDA_INTEROP=ON`).
  - Optional **NVIDIA DLSS Ray Reconstruction** (`-DENABLE_DLSS=ON`, external SDK required; builds cleanly with `-DENABLE_DLSS=OFF` using no proprietary SDK).
  - Pure-Python loopback TCP + shared-memory service ([python/simoptica_service/](python/simoptica_service/)) for cross-process / cross-Python-version rendering without importing native Vulkan in client processes.

---

## Repository Structure

| Path | Role |
|---|---|
| `include/simoptica/` | Public C++20 headers (`renderer.hpp`, `types.hpp`, `scene_types.hpp`, `rhi/`, `scene/`, `pipeline/`) |
| `src/` | Core C++20 implementation (`renderer.cpp`, `rhi/`, `scene/scene.cpp`, `pipeline/pbr_pipeline.cpp`, `pybind/simoptica_module.cpp`) |
| `shaders/` | Slang ray-query and ray-tracing shaders (`simoptica_common.slang`, `pass_primary.slang`, `pass_direct.slang`, `pass_indirect*.slang`, `pass_post.slang`) |
| `python/simoptica_service/` | Pure-Python resident worker & client over loopback TCP + shared memory |
| `examples/` | Self-contained synthetic quickstart and showcase renderer (`quickstart.py`) |
| `tests/` | Pytest verification suite covering core PBR, AOVs, async tickets, `simoptica_service`, VVL/SyncVal stress, and M3 material features |
| `scripts/` | Generic build helpers (`build_linux.sh`, `build_windows.ps1`) |
| `third_party/` | Pinned unmodified MIT/BSD header-only dependencies (`VERSIONS.md`) |
| `docs/` | Public MkDocs documentation and showcase renders |

---

## Building from Source

### Requirements

- **GPU**: Vulkan 1.3/1.4 GPU supporting `VK_KHR_acceleration_structure` and `VK_KHR_ray_query` (NVIDIA RTX GPU required for optional CUDA interop and DLSS-RR)
- **OS**: 64-bit Linux or Windows
- **Build tools**: CMake >= 3.22, C++20 compiler (GCC 11+ / Clang 15+ / MSVC 2022 19.30+), Vulkan Headers >= 1.3.260 & Loader, Slang SDK (`libslang`), Python 3.10+ with `pybind11` and `numpy`
- **Optional external SDKs** (not bundled): NVIDIA DLSS/NGX SDK (`-DENABLE_DLSS=ON -DDLSS_SDK_DIR=...`), CUDA Toolkit >= 12.0 (`-DENABLE_CUDA_INTEROP=ON`)

### Quick Build (No Proprietary SDK Required)

**Linux:**
```bash
ENABLE_DLSS=OFF ENABLE_CUDA_INTEROP=OFF bash scripts/build_linux.sh --clean
```

**Windows (PowerShell):**
```powershell
.\scripts\build_windows.ps1 -EnableDlss OFF -EnableCuda OFF -Clean
```

**Direct CMake (with optional DLSS-RR & CUDA):**
```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_DLSS=ON -DDLSS_SDK_DIR=/path/to/DLSS-SDK \
  -DENABLE_CUDA_INTEROP=ON \
  -DSLANG_ROOT=/path/to/slang \
  -DBUILD_PYTHON_MODULE=ON

cmake --build build --parallel
```

Built artifacts are written to `_bin/Release/` alongside packaged `shaders/`, `LICENSE`, `NOTICE`, and `third_party/*/LICENSE*`. See [docs/getting-started.md](docs/getting-started.md) for full dependency setup details.

---

## Python Quick Start

Run the bundled synthetic PBR + AOV example:

```bash
PYTHONPATH=_bin/Release python examples/quickstart.py --out quickstart_out
```

Or embed `simoptica` directly:

```python
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("_bin/Release").resolve()))
import simoptica

cfg = simoptica.RendererConfig()
cfg.width, cfg.height = 640, 480
cfg.denoiser = simoptica.DenoiserMode.DLSS_RR if simoptica.BUILD_ENABLE_DLSS else simoptica.DenoiserMode.OFF

renderer = simoptica.Renderer(cfg)
try:
    mat = simoptica.MaterialSpec()
    mat.base_color = [0.2, 0.55, 0.85, 1.0]
    mat.roughness = 0.35
    mid = renderer.create_material(mat)

    pos = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    mesh = renderer.add_mesh(pos, idx, material_id=mid)
    renderer.add_instance(mesh, np.eye(4, dtype=np.float32))

    light = simoptica.LightSpec()
    light.type = simoptica.LightType.POINT
    light.position = [0.5, 1.5, 2.0]
    light.intensity = 18.0
    light.radius = 0.3
    renderer.set_lights([light])

    cam = simoptica.CameraSpec()
    cam.camera_id = "main"
    cam.width, cam.height = 640, 480
    cam.fx = cam.fy = 550.0
    cam.cx, cam.cy = 320.0, 240.0
    pose = np.eye(4, dtype=np.float32)
    pose[2, 3] = 2.5
    cam.set_pose_row_major(pose)

    budget = simoptica.RenderBudget()
    budget.direct_samples = 1
    budget.indirect_samples = 4
    budget.denoiser = cfg.denoiser

    out = renderer.render_views([cam], budget, aovs=["base_color", "depth"])
    rgb = out["rgb"][0]  # (480, 640, 3) uint8
    print("Rendered:", rgb.shape, "in", f"{out['timing'].total_ms:.2f} ms")
finally:
    renderer.close()
```

---

## Running Tests

```bash
PYTHONPATH=_bin/Release:python pytest tests/ -v
# With Vulkan Validation Layers + Synchronization Validation enabled:
SIMOPTICA_VALIDATION=1 PYTHONPATH=_bin/Release:python pytest tests/ -v
```

---

## Acknowledgements, Licensing & Contributing

- Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE).
- Third-party dependency notices and shader tone-mapping attributions (Khronos PBR Neutral, Apache-2.0; Minimal AgX, MIT) are documented in [NOTICE](NOTICE) and [third_party/VERSIONS.md](third_party/VERSIONS.md).
- **NVIDIA DLSS Notice**: Optional DLSS Ray Reconstruction (`-DENABLE_DLSS=ON`) requires the NVIDIA NGX / DLSS SDK, distributed separately under NVIDIA's SDK license and not included in this repository.
- Contributions and vulnerability reports: see [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
