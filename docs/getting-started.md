# Getting Started

## System Requirements

| Component | Requirement |
|---|---|
| **GPU** | Vulkan 1.3/1.4 GPU with `VK_KHR_acceleration_structure` and `VK_KHR_ray_query` (NVIDIA RTX required for optional CUDA interop and DLSS-RR) |
| **Operating System** | 64-bit Linux or 64-bit Windows |
| **Compiler** | C++20: GCC 11+, Clang 15+, or MSVC 2022 (`19.30+`) |
| **Build Tools** | CMake >= 3.22 |
| **Core SDKs** | Vulkan Headers >= 1.3.260 & Loader, Slang SDK (`libslang`), Python 3.10+ with `pybind11` and `numpy` |
| **Optional SDKs** | NVIDIA DLSS / NGX SDK (`-DENABLE_DLSS=ON`), CUDA Toolkit >= 12.0 (`-DENABLE_CUDA_INTEROP=ON`) |

All other dependencies (`volk`, `VMA`, `GLM`, `tinygltf`, `nlohmann/json`, `stb`) are vendored unmodified under `third_party/` and verified by SHA-256 in `third_party/VERSIONS.md`.

---

## Building on Linux

### Baseline Build (No Proprietary SDK Required)

```bash
pip install numpy pybind11 pytest pillow
ENABLE_DLSS=OFF ENABLE_CUDA_INTEROP=OFF SLANG_ROOT=/path/to/slang \
  bash scripts/build_linux.sh --clean
```

### Full Build (With Optional DLSS-RR & CUDA Interop)

```bash
ENABLE_DLSS=ON ENABLE_CUDA_INTEROP=ON \
  SLANG_ROOT=/path/to/slang \
  DLSS_SDK_DIR=/path/to/DLSS-SDK \
  bash scripts/build_linux.sh --clean
```

---

## Building on Windows

Install the Vulkan SDK (which bundles Vulkan headers and Slang on Windows), Visual Studio 2022 (C++20), and Python 3.10+ (`pip install numpy pybind11 pytest pillow`).

### Baseline Build (No Proprietary SDK Required)

```powershell
.\scripts\build_windows.ps1 -EnableDlss OFF -EnableCuda OFF -Clean
```

### Full Build (With Optional DLSS-RR & CUDA Interop)

```powershell
$env:DLSS_SDK_DIR = "C:\path\to\DLSS-SDK"
.\scripts\build_windows.ps1 -EnableDlss ON -EnableCuda ON -Clean
```

---

## Direct CMake Configure & Build

Note that `ENABLE_DLSS` and `ENABLE_CUDA_INTEROP` default to `ON` in `CMakeLists.txt`. Pass `-DENABLE_DLSS=OFF` and/or `-DENABLE_CUDA_INTEROP=OFF` when building without those optional NVIDIA SDKs:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_DLSS=OFF \
  -DENABLE_CUDA_INTEROP=OFF \
  -DBUILD_PYTHON_MODULE=ON \
  -DSLANG_ROOT=/path/to/slang

cmake --build build --parallel
```

Built artifacts are written to `_bin/Release/`:
- Python extension module (`simoptica.cpython-*.so` / `simoptica.cp*-win_amd64.pyd`)
- Relocatable `shaders/` directory
- `LICENSE`, `NOTICE`, and `third_party/*/LICENSE*` notices

---

## Synthetic Quick Start

Run the self-contained studio PBR + AOV example:

```bash
PYTHONPATH=_bin/Release python examples/quickstart.py --out quickstart_out
```

This renders four PBR spheres (matte ceramic, brushed gold, clearcoat red, Beer-Lambert tinted refractive glass) and writes `quickstart_out/quickstart_rgb.png`.

---

## Running Unit Tests

```bash
# Standard GPU + service test suite
PYTHONPATH=_bin/Release:python pytest tests/ -v

# Strict Vulkan Validation Layers + Synchronization Validation (0 errors required)
SIMOPTICA_VALIDATION=1 PYTHONPATH=_bin/Release:python pytest tests/ -v

# CPU-only mock service tests (no GPU required)
PYTHONPATH=python pytest tests/test_m2_service.py -k "not real_gpu" -v
```
