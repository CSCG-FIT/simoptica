# Changelog

All notable changes to **SimOptica** are documented in this file.

## [0.1.0] — 2026-12-10

### Added
- Clean-room Apache-2.0 Vulkan 1.4 headless multi-view PBR path tracer (`simoptica_core` + pybind11 `simoptica` extension).
- Process-level `BackendRuntime` allowing safe repeated `Renderer` creation and teardown without Vulkan/NGX crashes.
- Explicit 5-pass Compute `VK_KHR_ray_query` pipeline (`PrimaryGBuffer` → `DirectLighting` → `IndirectGI/ExceptionFullTrace` → `DLSS-RR/Passthrough` → `PostAndOutput`) with optional `VK_KHR_ray_tracing_pipeline` indirect path.
- Physically-based material suite: GGX metallic-roughness, energy-conserving clearcoat VNDF + `(1 - cc*F_cc)` base attenuation, dielectric transmission/IOR up to 64 bounces (`max_surface_index`), decoupled `max_diffuse_bounces`, Beer-Lambert volume attenuation, `KHR_texture_transform`, GPU mipmaps + `SampleGrad`, and 40° crease-split normal synthesis (`MissingNormalMode`).
- Multi-camera batching (`render_views`, `render_views_into`, async `submit_views`/`collect_into`), OpenCV skew projection, per-camera 256×3 GPU response LUT, camera-ID-keyed temporal history isolation, and all G-buffer AOVs (`hdr`, `base_color`, `diffuse_albedo`, `normal_roughness`, `material`, `irradiance`, `motion`, `depth`).
- Optional CUDA–Vulkan external memory/timeline-semaphore DLPack interop (`export_cuda_view`) and optional NVIDIA DLSS Ray Reconstruction (`-DENABLE_DLSS=ON`).
- Pure-Python resident rendering service (`python/simoptica_service`) over loopback TCP + shared memory with lease fencing, idempotent replay, and crash recovery.
- High-throughput GIL-free C++ `simoptica.rgb_to_rgba()` helper.
- Comprehensive public documentation (`docs/`), synthetic PBR + AOV quickstart (`examples/quickstart.py`), and dual-platform validation test suite (`tests/`).
