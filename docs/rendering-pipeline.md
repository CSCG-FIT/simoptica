# Rendering Pipeline

SimOptica uses an explicit, deterministic **5-pass Compute RayQuery Vulkan 1.4 pipeline** designed for predictable multi-camera frame times, strict synchronization validation (`VK_LAYER_KHRONOS_validation` + SyncVal), and zero hidden global state.

---

## Explicit 5-Pass Architecture

1. **Pass 0 — SceneSync (`src/scene/scene.cpp`)**:
   - Batches rigid instance transforms into a 2-slot TLAS ring (eliminating per-frame acceleration structure allocation).
   - Executes GPU BLAS refits (`update_mesh_vertices`) or full BLAS rebuilds (`update_mesh_geometry`) with previous-frame vertex snapshots for exact per-pixel motion vectors.
2. **Pass 1 — PrimaryGBuffer + Guides (`shaders/pass_primary.slang`)**:
   - Traces primary visibility via `VK_KHR_ray_query` using exact OpenCV pinhole intrinsics (including camera `skew`) and optional Halton sub-pixel jitter.
   - Outputs compact primary hit data, screen-space motion vectors, linear view depth, and DLSS Ray Reconstruction guide buffers (`diffuse_albedo`, `specular_albedo`, `normal_roughness`, `specular_hit_dist`).
   - Computes analytical screen-space ray differentials for GPU mipmapped texture filtering (`SampleGrad`).
   - Enqueues refractive/clearcoat/complex-specular pixels into an explicit `ExceptionQueue` (sky pixels bypass indirect/exception queues).
3. **Pass 2 — DirectLighting (`shaders/pass_direct.slang`)**:
   - Evaluates Next-Event Estimation (NEE) over analytic directional, spherical point, and disk spot lights with finite-radius area sampling for physically broad specular reflections and soft penumbrae.
   - Traces colored shadow transmittance rays through transmissive and alpha-blended media.
4. **Pass 3 — IndirectGI + ExceptionFullTrace (`shaders/pass_indirect.slang` / `shaders/pass_indirect_rt.slang`)**:
   - Traces multi-bounce indirect paths using VNDF GGX importance sampling and energy-proportional Russian Roulette.
   - Decouples opaque diffuse bounce depth (`max_diffuse_bounces`, default `2`) from deep dielectric/specular transport (`max_surface_index`, up to `64`), allowing glass/water refraction without inflating opaque diffuse cost.
   - Optional `use_rt_pipeline_indirect=True` executes the equivalent multi-bounce integrator via `VK_KHR_ray_tracing_pipeline`.
5. **Pass 4 — Denoise (`src/rhi/denoiser.cpp`)**:
   - Evaluates **NVIDIA DLSS Ray Reconstruction** per camera slot (when built with `-DENABLE_DLSS=ON` and enabled by both `RendererConfig.denoiser` and `RenderBudget.denoiser`), or executes a bit-exact `PassthroughDenoiser` copy.
6. **Pass 5 — PostAndOutput (`shaders/pass_post.slang`)**:
   - Applies white balance 3×3 matrix, linear exposure, selected tonemapper (`Linear`, `ACES`, `Clip`, `KhronosPBRNeutral`, `AgX`), brightness/contrast/saturation/vignette, sRGB OETF, optional per-camera GPU 256×3 `response_lut`, and packs contiguous RGB8 for host readback or CUDA DLPack export.

---

## Shading & Physical Correctness Highlights

- **Energy-Conserving Clearcoat**: Clearcoat lobes use GGX VNDF sampling with microfacet Fresnel `F_cc(V·H)` and `(1 - clearcoat * F_cc)` base-layer attenuation.
- **Resting-Contact Ray Bias**: Secondary and transmitted rays apply geometric-normal offset bias to prevent glass/tabletop contact tunneling and self-intersection dark bands.
- **40° Edge-Based Crease Normals (`MissingNormalMode`)**: For glTF primitives authored without `NORMAL`, SimOptica's default `CREASE_SMOOTH` mode splits vertices across sharp edges (`>= 40°`) while area/angle-averaging smooth curved surfaces (cylinders, bevels, glassware) in double precision. `FLAT` (strict glTF 2.0 §3.7.2.1) and `SMOOTH` are selectable via `RendererConfig`.
- **GPU Mipmaps & `SampleGrad`**: Uploaded and glTF-embedded textures generate full GPU mip chains and are sampled via ray-differential `SampleGrad` to prevent specular/albedo aliasing on high-frequency wood grain and fabrics.
- **Per-Camera Temporal Isolation**: Each `camera_id` owns an independent `CameraSlot` (DLSS-RR feature handle, previous view-projection matrix, instance transform history, dynamic vertex history, and RNG frame counter). Interleaved multi-camera rendering produces bit-identical output to standalone per-camera rendering.
