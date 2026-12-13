#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0
#
# Generic Linux build script for SimOptica.
#
# Examples:
#   # DLSS-free, CUDA-free baseline build (no proprietary SDK required):
#   ENABLE_DLSS=OFF ENABLE_CUDA_INTEROP=OFF bash scripts/build_linux.sh
#
#   # Full build with optional NVIDIA DLSS-RR and CUDA interop:
#   DLSS_SDK_DIR=/path/to/DLSS-SDK SLANG_ROOT=/path/to/slang bash scripts/build_linux.sh --clean
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-$(command -v python3)}
JOBS=${JOBS:-$(nproc)}
ENABLE_DLSS=${ENABLE_DLSS:-OFF}
ENABLE_CUDA_INTEROP=${ENABLE_CUDA_INTEROP:-OFF}
BUILD_DIR=${BUILD_DIR:-"$REPO/build"}
OUT_DIR=${OUT_DIR:-"$REPO/_bin/Release"}
CLEAN=0

for arg in "$@"; do
  case "$arg" in
    --clean) CLEAN=1 ;;
    *)
      echo "Usage: $0 [--clean]" >&2
      exit 2
      ;;
  esac
done

if [[ "$CLEAN" -eq 1 && -d "$BUILD_DIR" ]]; then
  CANON_BUILD=$(realpath -m "$BUILD_DIR")
  CANON_REPO=$(realpath -m "$REPO")
  if [[ "$CANON_BUILD" == "/" || "$CANON_BUILD" == "$CANON_REPO" || "$CANON_REPO" == "$CANON_BUILD"/* ]]; then
    echo "ERROR: Refusing to clean unsafe BUILD_DIR: $CANON_BUILD" >&2
    exit 1
  fi
  rm -rf "$CANON_BUILD"
fi

CMAKE_ARGS=(
  -S "$REPO"
  -B "$BUILD_DIR"
  -DCMAKE_BUILD_TYPE=Release
  -DENABLE_DLSS="$ENABLE_DLSS"
  -DENABLE_CUDA_INTEROP="$ENABLE_CUDA_INTEROP"
  -DBUILD_PYTHON_MODULE=ON
  -DPython_EXECUTABLE="$PYTHON"
  -DSIMOPTICA_OUTPUT_DIR="$OUT_DIR"
)

if [[ -n "${SLANG_ROOT:-}" ]]; then
  CMAKE_ARGS+=(-DSLANG_ROOT="$SLANG_ROOT")
fi
if [[ "$ENABLE_DLSS" == "ON" ]]; then
  if [[ -z "${DLSS_SDK_DIR:-}" ]]; then
    echo "ERROR: ENABLE_DLSS=ON requires DLSS_SDK_DIR to point to your NVIDIA DLSS SDK root." >&2
    exit 1
  fi
  CMAKE_ARGS+=(-DDLSS_SDK_DIR="$DLSS_SDK_DIR")
fi
if [[ -n "${SIMOPTICA_PYBIND11_DIR:-}" ]]; then
  CMAKE_ARGS+=(-DSIMOPTICA_PYBIND11_DIR="$SIMOPTICA_PYBIND11_DIR")
else
  PYBIND11_CMAKE_DIR=$("$PYTHON" -c "import pybind11; print(pybind11.get_cmake_dir())" 2>/dev/null || true)
  if [[ -n "$PYBIND11_CMAKE_DIR" ]]; then
    CMAKE_ARGS+=(-DCMAKE_PREFIX_PATH="$PYBIND11_CMAKE_DIR")
  fi
fi

echo "=== SimOptica Linux Build: ENABLE_DLSS=$ENABLE_DLSS ENABLE_CUDA_INTEROP=$ENABLE_CUDA_INTEROP ==="
cmake "${CMAKE_ARGS[@]}"
cmake --build "$BUILD_DIR" --parallel "$JOBS"

"$PYTHON" -c "
import sys
sys.path.insert(0, '$OUT_DIR')
import simoptica
print('IMPORTED:', simoptica.__file__, 'DLSS=', simoptica.BUILD_ENABLE_DLSS, 'CUDA=', simoptica.BUILD_ENABLE_CUDA_INTEROP)
"
