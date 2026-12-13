# Configuration & Build Reference

## CMake Options

| Option | Default | Description |
|---|---|---|
| `ENABLE_DLSS` | `ON` | Enable NVIDIA DLSS Ray Reconstruction (`DLSS_SDK_DIR` required when `ON`; pass `-DENABLE_DLSS=OFF` for SDK-free builds) |
| `ENABLE_CUDA_INTEROP` | `ON` | Enable CUDA External Memory & Timeline Semaphore DLPack interop (requires CUDA Toolkit >= 12.0; pass `-DENABLE_CUDA_INTEROP=OFF` to disable) |
| `BUILD_PYTHON_MODULE` | `ON` | Build the `simoptica` pybind11 Python extension module |
| `SLANG_ROOT` | `""` | Path to Slang SDK root (`include/` and `lib/`); auto-detected from `$VULKAN_SDK` on Windows |
| `DLSS_SDK_DIR` | `""` | Path to NVIDIA DLSS/NGX SDK root (also read from `$DLSS_SDK_DIR`) |
| `SIMOPTICA_PYBIND11_DIR` | `""` | Optional path to a local pybind11 source directory for offline builds |
| `SIMOPTICA_OUTPUT_DIR` | `${CMAKE_SOURCE_DIR}/_bin/$<CONFIG>` | Output directory for `simoptica` module, packaged shaders, and license notices |

---

## Runtime Environment Variables

| Variable | Description |
|---|---|
| `SIMOPTICA_VALIDATION=1` | Enable Vulkan Validation Layers (`VK_LAYER_KHRONOS_validation`) + Synchronization Validation globally on first `Renderer` creation (legacy alias `VIBOT_VALIDATION=1` also accepted) |
| `SIMOPTICA_SHADER_DIR` | Override runtime `.slang` shader directory (by default SimOptica resolves `shaders/` adjacent to the loaded `simoptica` binary, falling back to the build source tree) |
| `SIMOPTICA_BIN_DIR` | Optional override used by tests to locate the built `simoptica` extension directory |
| `SIMOPTICA_SERVICE_AUTH_TOKEN` | Shared authentication secret enforced by `simoptica_service.worker` |
| `SIMOPTICA_ASSETS_ROOT` | Optional path to external glTF booth fixtures for optional integration tests |

---

## Packaging & Relocatability

Building the default `ALL` target (or `simoptica_sync_runtime_files`) places a self-contained layout in `SIMOPTICA_OUTPUT_DIR` (`_bin/Release/` by default):

- `simoptica.cpython-*.so` (Linux, with `-Wl,-rpath,$ORIGIN`) or `simoptica.cp*-win_amd64.pyd` (Windows)
- `shaders/*.slang` (automatically refreshed on every incremental build via the `ALL` target)
- `LICENSE`, `NOTICE`, and `third_party/<lib>/LICENSE*`
- On Windows: `slang.dll` (and `nvngx_dlssd.dll` when `ENABLE_DLSS=ON`) copied beside `simoptica*.pyd`
- On Linux: `libnvidia-ngx-dlssd.so*` copied beside `simoptica*.so` when `ENABLE_DLSS=ON`

> **Proprietary Redistribution Note**: If you distribute prebuilt binary wheels/archives compiled with `-DENABLE_DLSS=ON` or `-DENABLE_CUDA_INTEROP=ON`, ensure compliance with NVIDIA's DLSS/NGX and CUDA redistribution terms. Source releases of SimOptica contain zero NVIDIA proprietary headers or binaries.
