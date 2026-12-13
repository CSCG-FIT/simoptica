# SimOptica

<a href="https://github.com/CSCG-FIT/simoptica/blob/main/LICENSE" target="_blank"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
<a href="https://www.vulkan.org/" target="_blank"><img src="https://img.shields.io/badge/Vulkan-1.4-AC162C.svg" alt="Vulkan 1.4"></a>
<a href="https://www.python.org/" target="_blank"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+"></a>

**SimOptica** is a clean-room, headless-first, multi-view **Vulkan 1.4 physically-based path tracer** built for **embodied AI simulation, robotic manipulation policy evaluation, sim-to-real visual alignment, and high-throughput synthetic data generation**.

It ships as an embeddable C++20 / Python extension (`import simoptica`) and a pure-Python resident rendering service (`simoptica_service`) with zero GUI/windowing dependencies.

---

## Multi-Camera & Scene Showcase

SimOptica natively renders synchronized multi-camera robotic observations (overhead + dual wrist cameras) in a single command-buffer submission with isolated per-camera temporal/DLSS-RR history slots and per-camera GPU 256×3 response LUTs.

![Synchronized multi-camera views: Overhead, Left Wrist, and Right Wrist](images/multiview_triplet.jpg)

| Dual-Arm Workstation & Specular Materials | Multi-Bounce Glass & Fluid Transmission |
|---|---|
| ![Dual-arm metallic trays and wood-grain tabletop](images/showcase_workstation.jpg) | ![Refractive glass flask and beaker with water](images/showcase_glass_transmission.jpg) |

---

## Physically-Based Materials & G-Buffer AOVs

SimOptica supports GGX metallic-roughness PBR, energy-conserving clearcoat VNDF, multi-bounce dielectric refraction (up to 64 bounces), Beer-Lambert volume attenuation, and full G-buffer AOV capture (`base_color`, `diffuse_albedo`, `normal_roughness`, `material`, `irradiance`, `motion`, `depth`, `hdr`) generated cleanly via [`examples/quickstart.py`](https://github.com/CSCG-FIT/simoptica/blob/main/examples/quickstart.py):

![Synthetic PBR materials and G-buffer AOV breakdown](images/showcase_pbr_aovs.jpg)

---

## Architecture Overview

```mermaid
flowchart LR
    Py["Python / C++ Host<br/>(simoptica.Renderer or SimOpticaServiceClient)"] --> Sync["Pass 0: SceneSync<br/>(TLAS 2-Slot Ring, Dynamic BLAS Refit/Rebuild)"]
    Sync --> Prim["Pass 1: PrimaryGBuffer + Guides<br/>(Compute RayQuery, G-Buffer & DLSS Guides)"]
    Prim --> Direct["Pass 2: DirectLighting<br/>(Soft Area Lights, MIS/NEE, Shadow Transmittance)"]
    Direct --> GI["Pass 3: IndirectGI + ExceptionFullTrace<br/>(Opaque GI Cap + 64-Bounce Glass/Clearcoat)"]
    GI --> Denoise["Pass 4: Denoise<br/>(Optional DLSS-RR or Passthrough)"]
    Denoise --> Post["Pass 5: PostAndOutput<br/>(WB, Tonemap, GPU 256x3 LUT, RGB8 / AOVs / CUDA DLPack)"]
```

---

## Documentation Guide

- **[Getting Started](getting-started.md)** — Requirements, generic Linux & Windows CMake builds (`ENABLE_DLSS=ON/OFF`), quick start, and unit tests.
- **[Python API Reference](python-api.md)** — Authoritative reference for `Renderer`, `RendererConfig`, `CameraSpec`, `RenderBudget`, `MaterialSpec`, `LightSpec`, async `RenderTicket`, `CudaViewHandle`, `rgb_to_rgba`, and the glTF extension support matrix.
- **[Rendering Pipeline](rendering-pipeline.md)** — Detailed walkthrough of the 5-pass Compute RayQuery pipeline, PBR BRDF / clearcoat VNDF / Beer-Lambert volume attenuation, 40° crease-split normals, GPU mipmaps + `SampleGrad`, and per-camera history isolation.
- **[Resident Service](renderer-service.md)** — Running `simoptica_service` for multi-process workloads, shared-memory array lifetimes, crash recovery (`on_reconnect`), and loopback security boundaries.
- **[Configuration & Build](configuration.md)** — CMake build options, `SIMOPTICA_*` environment variables, shader/pipeline caches, and runtime packaging.
