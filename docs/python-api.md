# Python API Reference

The compiled extension module (`simoptica`) is located in `_bin/Release/`. Add `_bin/Release` (and `python/` if using `simoptica_service`) to `PYTHONPATH` or `sys.path`.

---

## Coordinate & Matrix Conventions

- **World Space**: Right-handed, **Y-up** (`+X` right, `+Y` up, `+Z` toward viewer).
- **Camera Pose**: `CameraSpec.world_from_camera` transforms camera-local points to world space (camera looks along `-Z`, `+Y` up). Use `cam.set_pose_row_major(mat4x4)` to pass standard row-major `(4, 4) float32` NumPy matrices.
- **Instance Transforms**: `add_instance(mesh_id, mat4x4)` and `set_instance_transforms(handles, matrices)` accept standard row-major `(4, 4)` / `(N, 4, 4) float32` NumPy arrays and convert internally to column-major GPU matrices.
- **Texture UV Origin**: `(0, 0)` is the top-left corner of uploaded `(H, W, C) uint8` images (matching glTF 2.0).

---

## Module Constants & Helpers

| Symbol | Type | Description |
|---|---|---|
| `simoptica.__version__` | `str` | Semantic version string (e.g. `"0.1.0"`) |
| `simoptica.BUILD_ENABLE_DLSS` | `bool` | Whether compiled with `-DENABLE_DLSS=ON` |
| `simoptica.BUILD_ENABLE_CUDA_INTEROP` | `bool` | Whether compiled with `-DENABLE_CUDA_INTEROP=ON` |
| `simoptica.rgb_to_rgba(rgb, alpha=255)` | function | Fast GIL-free C++ `(H, W, 3) uint8` → `(H, W, 4) uint8` packer (strict `uint8` dtype) |
| `simoptica.shutdown_runtime()` | function | Explicitly destroy process-wide cached `BackendRuntime` instances (also registered with `atexit`) |

---

## Configuration & Specifications

### `RendererConfig`

| Field | Type | Default | Description |
|---|---|---|---|
| `cuda_device` | `int` | `-1` | CUDA device index (`-1` = auto-select first discrete Vulkan RT GPU) |
| `width`, `height` | `int` | `1280`, `720` | Default viewport dimensions |
| `denoiser` | `DenoiserMode` | `DLSS_RR` | Session-wide denoiser gate: `OFF` forces denoising off for all calls; `DLSS_RR` honors per-call `RenderBudget.denoiser` |
| `require_dlss` | `bool` | `False` | Fail explicitly if DLSS-RR is requested/configured but unavailable (conflicts with `denoiser=OFF`) |
| `enable_validation` | `bool` | `False` | Enable Vulkan Validation + SyncVal (must be enabled on first `Renderer` in process or via `SIMOPTICA_VALIDATION=1`) |
| `enable_cuda_interop` | `bool` | `False` | Enable Vulkan–CUDA external memory & timeline semaphore export |
| `missing_normal_mode` | `MissingNormalMode` | `CREASE_SMOOTH` | Normal synthesis for glTF primitives lacking `NORMAL`: `CREASE_SMOOTH`, `FLAT`, or `SMOOTH` |
| `missing_normal_crease_deg` | `float` | `40.0` | Crease angle threshold (degrees) for `CREASE_SMOOTH` |
| `shader_dir` | `str` | `""` | Override shader directory (defaults to packaged `shaders/` beside module) |
| `pipeline_cache_dir` | `str` | `""` | On-disk Vulkan pipeline & SPIR-V cache directory |
| `ngx_data_dir` | `str` | `""` | Optional directory for NVIDIA NGX runtime data |

### `CameraSpec`

- `camera_id: str` (non-empty, unique per batch; keys temporal/DLSS-RR history)
- `width: int`, `height: int`
- `fx, fy, cx, cy, skew: float` (full OpenCV pinhole intrinsics including skew)
- `near_plane: float = 0.02`, `far_plane: float = 100.0`
- `set_pose_row_major(mat4x4)` — set `world_from_camera` from `(4, 4) float32` row-major array
- `set_response_lut(lut)` / `clear_response_lut()` — optional `(256, 3)` / 768-byte `uint8` per-camera GPU sRGB response LUT
- `reset_history: bool = False` — force temporal history reset on this frame

### `RenderBudget`

| Field | Type | Default | Description |
|---|---|---|---|
| `direct_samples` | `int` | `1` | Direct lighting rounds per pixel |
| `indirect_samples` | `int` | `4` | Indirect GI rays per pixel |
| `max_surface_index` | `int` | `1` | Max path depth for transmission/specular (must be in `1..64`; values outside range raise `ValueError`; per-material `max_surface_index` can raise effective depth up to 64) |
| `max_diffuse_bounces` | `int` | `2` | Opaque diffuse bounce cap (`0` = follow `max_surface_index`) |
| `denoiser` | `DenoiserMode` | `DLSS_RR` | Per-call denoiser (`OFF` or `DLSS_RR`), gated by `RendererConfig.denoiser` |
| `seed_salt` | `int` | `0` | Deterministic RNG seed salt |
| `enable_jitter` | `bool` | `False` | Sub-pixel Halton jitter when DLSS-RR is active |
| `use_rt_pipeline_indirect` | `bool` | `False` | Use `VK_KHR_ray_tracing_pipeline` instead of default Compute RayQuery |

### `MaterialSpec` & glTF 2.0 Support Matrix

| Feature / Extension | Status | Notes |
|---|---|---|
| `pbrMetallicRoughness` | Supported | `base_color`, `roughness`, `metallic`, `base_color_texture`, `metallic_roughness_texture` |
| `normalTexture`, `occlusionTexture`, `emissiveTexture` | Supported | `normal_scale`, `occlusion_strength`, `emissive` |
| `alphaMode` (`OPAQUE`, `MASK`, `BLEND`) | Supported | `alpha_cutoff`, `double_sided`; `BLEND` with `transmission > 0.001` prioritizes dielectric refraction |
| `KHR_materials_ior` | Supported | `ior` (default `1.5`) |
| `KHR_materials_specular` | Supported | `specular_factor`, `specular_color` (scalar/factor; specular textures not yet parsed from glTF) |
| `KHR_materials_clearcoat` | Supported (subset) | `clearcoat_factor`, `clearcoat_roughness`, `clearcoat_texture`, `clearcoat_roughness_texture` with energy-conserving VNDF + `(1 - cc*F_cc)` base attenuation; separate `clearcoatNormalTexture` is not parsed |
| `KHR_materials_transmission` | Supported | `transmission` scalar + `transmission_texture` (red channel) |
| `KHR_materials_volume` | Supported (subset) | Beer-Lambert `attenuation_color` & `attenuation_distance`; glTF `thicknessFactor` thin-walled vs volumetric classification is not currently differentiated |
| `KHR_texture_transform` | Supported | `uv_transform` (offset, rotation, scale) |
| `SIMOPTICA_materials_pathtracing` | Supported | `maxBounces` → per-material `max_surface_index` (legacy alias `VIBOT_materials_pathtracing` also accepted) |

### `LightSpec`

- `type`: `LightType.DIRECTIONAL`, `LightType.POINT`, `LightType.SPOT`
- `position`, `direction` (or `rotation_deg` with `use_euler=True`), `color`, `intensity`, `radius` (soft spherical/disk area light radius), `range`, `inner_cone_deg`, `outer_cone_deg`, `enabled`
- `attenuation_mode`:
  - `0`: None (`1.0`)
  - `1`: Linear range (`clamp(1 - d / range, 0, 1)` when `range > 0`, else `1 / (1 + d)`)
  - `2`: Smooth inverse-square (`1 / (1 + d²)`, default)
  - `3`: Physical inverse-square (`1 / (d² + 0.01)`)

---

## `Renderer` Lifecycle & Rendering API

### Scene & Lifecycle Methods
- `Renderer(config=RendererConfig())`, `close()`, `is_closed`, `device_info()`, `stats()`, `reset_stats()`, `wait_idle()`
- `reset_history(camera_id="")` — reset one camera (`camera_id != ""`) or all cameras (`camera_id == ""`)
- `camera_history_frames(camera_id) -> int`
- `create_texture(pixels, srgb=True) -> int`, `update_texture(tex_id, pixels)`, `destroy_texture(tex_id)` — `pixels` is `(H, W, C) uint8` with `C in {1, 3, 4}`
- `create_material(spec) -> int`, `update_material(mat_id, spec)`, `destroy_material(mat_id)`
- `load_glb(path) -> list[int]` — returns list of created `mesh_id` handles (one per glTF primitive)
- `add_mesh(positions, indices, normals=None, uvs=None, material_id=..., dynamic=False) -> int`
- `update_mesh_vertices(mesh_id, positions, normals=None)` — GPU BLAS refit for fixed-topology deformable meshes (preserves previous-frame positions for accurate motion vectors)
- `update_mesh_geometry(mesh_id, positions, indices, normals=None, active_triangle_count=-1, topology_changed=True)` — BLAS rebuild for topology-changing meshes (zeros motion vectors across topology changes)
- `remove_mesh(mesh_id)`
- `add_instance(mesh_id, matrix, visible=True) -> int`, `set_instance_transforms(handles, matrices)`, `set_instance_visible(inst_id, visible)`, `remove_instance(inst_id)`
- `set_lights(lights)`, `set_environment(env)`, `set_tonemap(tonemap)`, `clear_scene()`

### Multi-View Rendering & AOVs
- **`render_views(views, budget=RenderBudget(), aovs=[]) -> dict`**:
  Returns `{"rgb": list[(H, W, 3) uint8], "aovs": list[dict[str, ndarray]], "timing": SubmitTimingBreakdown, "timeline_value": int}`.
  Views of matching `(width, height)` are automatically grouped and recorded into a single command buffer while preserving output order.
- **`render_views_into(views, budget, out_rgb_list, aovs=[]) -> dict`**:
  Writes rendered RGB8 directly into caller-owned contiguous writable `(H, W, 3) uint8` NumPy arrays (avoiding per-call host array allocation; note that one staging-to-caller `memcpy` still occurs). Rejects overlapping buffers.
- **Async Ticket API (`submit_views` / `collect_into` / `cancel_pending`)**:
  - At most **one** in-flight `RenderTicket` may exist per `Renderer`.
  - `collect_into(ticket, out_rgb_list, timeout_ms=None)` waits for the Vulkan timeline semaphore (`TimeoutError` on expiration; ticket remains active for retry or `cancel_pending()`).
  - Tickets are bound to their originating `renderer_id`; passing a foreign ticket raises `ValueError`.
- **Supported AOV Names**: `hdr` (`float32 (H,W,4)`), `base_color` (`float32 (H,W,4)`), `diffuse_albedo` (`float32 (H,W,4)`), `normal_roughness` (`float32 (H,W,4)`), `material` (`float32 (H,W,4)`), `irradiance` (`float32 (H,W,4)`), `motion` (`float32 (H,W,2)`), `depth` (`float32 (H,W)`).

### CUDA–Vulkan DLPack Interop
- **`export_cuda_view(view_index, cuda_stream=0) -> CudaViewHandle`**:
  Returns a `CudaViewHandle` implementing `__dlpack__(stream=...)` and `__dlpack_device__()` for zero-copy import into PyTorch (`torch.from_dlpack(handle)`), CuPy, or Warp.
  - Synchronizes the consumer CUDA stream against SimOptica's external Vulkan timeline semaphore before read access.
  - Records consumer stream completion when the DLPack capsule is garbage-collected so SimOptica will not overwrite the exported buffer while still in use.
