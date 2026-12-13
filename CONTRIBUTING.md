# Contributing to SimOptica

Thank you for your interest in contributing to **SimOptica**.

## Licensing & Provenance Requirements

- SimOptica is licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)).
- Every first-party source, shader, build, script, and test file must begin with:
  ```text
  SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
  SPDX-License-Identifier: Apache-2.0
  ```
- **Clean-room policy**: Do not copy or adapt code from GPL/LGPL or proprietary renderers. Any adapted permissive open-source reference routine (Apache-2.0, MIT, BSD) must preserve its upstream copyright notice and be recorded in [NOTICE](NOTICE).
- Do not commit NVIDIA DLSS/NGX SDK headers, binaries, or build artifacts.

## Development Setup

1. Build SimOptica locally (see [docs/getting-started.md](docs/getting-started.md)):
   ```bash
   # Linux (no proprietary SDK required)
   ENABLE_DLSS=OFF ENABLE_CUDA_INTEROP=OFF bash scripts/build_linux.sh --clean
   ```
   ```powershell
   # Windows
   .\scripts\build_windows.ps1 -EnableDlss OFF -EnableCuda OFF -Clean
   ```
2. Run the full verification suite with Vulkan Validation Layers + Synchronization Validation enabled:
   ```bash
   SIMOPTICA_VALIDATION=1 PYTHONPATH=_bin/Release:python pytest tests/ -v
   ```
   All tests must pass with **0 Vulkan validation errors** (`validation_error_count == 0`).

## Pull Request Checklist

- C++20 code compiles with zero warnings under MSVC `/W4` and GCC/Clang `-Wall -Wextra -Wpedantic`.
- Public C++/Python API changes update [docs/python-api.md](docs/python-api.md) and pybind11 docstrings in `src/pybind/simoptica_module.cpp`.
- Shader changes are verified on both the default Compute RayQuery path and `use_rt_pipeline_indirect=True`.
- Shell scripts use LF (`\n`) line endings.
- No hardcoded machine paths, credentials, or external private assets in code or tests.
