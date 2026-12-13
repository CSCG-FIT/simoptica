# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.22)
project(SimOptica VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Compiler sanity assertions (Spec 2)
if(MSVC)
  if(MSVC_VERSION LESS 1930)
    message(FATAL_ERROR "SimOptica requires MSVC 2022 (19.30+) for C++20 support.")
  endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 11.0)
    message(FATAL_ERROR "SimOptica requires GCC 11+ for C++20 support.")
  endif()
endif()

option(ENABLE_DLSS "Enable NVIDIA DLSS Ray Reconstruction (NGX)" ON)
option(ENABLE_CUDA_INTEROP "Enable CUDA External Memory / Semaphore DLPack interop" ON)
option(BUILD_PYTHON_MODULE "Build the Python `simoptica` extension module" ON)
set(DLSS_SDK_DIR "" CACHE PATH "Path to NVIDIA DLSS SDK root (containing include/ and lib/)")
set(SLANG_ROOT "" CACHE PATH "Path to Slang SDK root (containing include/ and lib/)")
set(SIMOPTICA_PYBIND11_DIR "" CACHE PATH "Path to local pybind11 source directory")
set(SIMOPTICA_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/_bin/$<CONFIG>" CACHE STRING "Output directory for built artifacts")

# ---------------------------------------------------------------------------
# Vulkan Headers (volk loads all entry points dynamically; no static loader needed)
# ---------------------------------------------------------------------------
find_package(Vulkan REQUIRED)
if(NOT EXISTS "${Vulkan_INCLUDE_DIR}/vulkan/vulkan.h")
  message(FATAL_ERROR "Vulkan headers not found under Vulkan_INCLUDE_DIR=${Vulkan_INCLUDE_DIR}")
endif()
file(READ "${Vulkan_INCLUDE_DIR}/vulkan/vulkan_core.h" _vk_core_h)
string(REGEX MATCH "#define VK_HEADER_VERSION ([0-9]+)" _vk_ver_match "${_vk_core_h}")
set(SIMOPTICA_VK_HEADER_VERSION "${CMAKE_MATCH_1}")
message(STATUS "SimOptica: Vulkan_INCLUDE_DIR=${Vulkan_INCLUDE_DIR} (VK_HEADER_VERSION=${SIMOPTICA_VK_HEADER_VERSION})")
if(SIMOPTICA_VK_HEADER_VERSION LESS 260)
  message(FATAL_ERROR "SimOptica requires Vulkan Headers >= 1.3.260 (found VK_HEADER_VERSION=${SIMOPTICA_VK_HEADER_VERSION})")
endif()

# ---------------------------------------------------------------------------
# Slang (resident libslang session; works with Windows Vulkan SDK or Linux Slang tarball)
# ---------------------------------------------------------------------------
if(NOT SLANG_ROOT)
  if(DEFINED ENV{SLANG_ROOT} AND EXISTS "$ENV{SLANG_ROOT}")
    set(SLANG_ROOT "$ENV{SLANG_ROOT}")
  elseif(WIN32 AND DEFINED ENV{VULKAN_SDK} AND EXISTS "$ENV{VULKAN_SDK}/Include/slang/slang.h")
    set(SLANG_ROOT "$ENV{VULKAN_SDK}")
  endif()
endif()

find_path(SLANG_INCLUDE_DIR
  NAMES slang.h
  HINTS
    "${SLANG_ROOT}/include"
    "${SLANG_ROOT}/Include/slang"
    "${SLANG_ROOT}/Include"
    "${Vulkan_INCLUDE_DIR}/slang"
  NO_DEFAULT_PATH
)
if(NOT SLANG_INCLUDE_DIR)
  find_path(SLANG_INCLUDE_DIR NAMES slang.h PATH_SUFFIXES slang)
endif()

find_library(SLANG_LIBRARY
  NAMES slang slang-compiler libslang
  HINTS
    "${SLANG_ROOT}/lib"
    "${SLANG_ROOT}/Lib"
  NO_DEFAULT_PATH
)
if(NOT SLANG_LIBRARY)
  find_library(SLANG_LIBRARY NAMES slang slang-compiler)
endif()

if(NOT SLANG_INCLUDE_DIR OR NOT SLANG_LIBRARY)
  message(FATAL_ERROR "SimOptica requires Slang headers and libslang (SLANG_ROOT=${SLANG_ROOT}, SLANG_INCLUDE_DIR=${SLANG_INCLUDE_DIR}, SLANG_LIBRARY=${SLANG_LIBRARY})")
endif()
message(STATUS "SimOptica: Slang include=${SLANG_INCLUDE_DIR}, lib=${SLANG_LIBRARY}")

# ---------------------------------------------------------------------------
# Optional NVIDIA DLSS-RR (NGX)
# ---------------------------------------------------------------------------
set(SIMOPTICA_DLSS_AVAILABLE OFF)
if(ENABLE_DLSS)
  if(NOT DLSS_SDK_DIR AND DEFINED ENV{DLSS_SDK_DIR})
    set(DLSS_SDK_DIR "$ENV{DLSS_SDK_DIR}")
  endif()
  if(NOT DLSS_SDK_DIR OR NOT EXISTS "${DLSS_SDK_DIR}/include/nvsdk_ngx_vk.h" OR NOT EXISTS "${DLSS_SDK_DIR}/include/nvsdk_ngx_helpers_dlssd_vk.h")
    message(FATAL_ERROR
      "ENABLE_DLSS=ON requires DLSS_SDK_DIR containing BOTH include/nvsdk_ngx_vk.h and include/nvsdk_ngx_helpers_dlssd_vk.h. "
      "Current DLSS_SDK_DIR='${DLSS_SDK_DIR}'. Pass -DENABLE_DLSS=OFF to build without DLSS-RR.")
  endif()
  if(WIN32)
    set(DLSS_NGX_LIB_REL "${DLSS_SDK_DIR}/lib/Windows_x86_64/x64/nvsdk_ngx_d.lib")
    set(DLSS_NGX_LIB_DBG "${DLSS_SDK_DIR}/lib/Windows_x86_64/x64/nvsdk_ngx_d_dbg.lib")
    if(NOT EXISTS "${DLSS_NGX_LIB_REL}")
      message(FATAL_ERROR "Missing Windows NGX import lib: ${DLSS_NGX_LIB_REL}")
    endif()
    set(DLSS_RUNTIME_DIR "${DLSS_SDK_DIR}/lib/Windows_x86_64/rel")
    if(NOT EXISTS "${DLSS_RUNTIME_DIR}/nvngx_dlssd.dll")
      message(FATAL_ERROR "ENABLE_DLSS=ON requires nvngx_dlssd.dll under ${DLSS_RUNTIME_DIR}")
    endif()
  else()
    set(DLSS_NGX_LIB_REL "${DLSS_SDK_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a")
    set(DLSS_NGX_LIB_DBG "${DLSS_NGX_LIB_REL}")
    if(NOT EXISTS "${DLSS_NGX_LIB_REL}")
      message(FATAL_ERROR "Missing Linux NGX static lib: ${DLSS_NGX_LIB_REL}")
    endif()
    set(DLSS_RUNTIME_DIR "${DLSS_SDK_DIR}/lib/Linux_x86_64/rel")
    file(GLOB _dlssd_check "${DLSS_RUNTIME_DIR}/libnvidia-ngx-dlssd.so*")
    if(NOT _dlssd_check)
      message(FATAL_ERROR "ENABLE_DLSS=ON requires libnvidia-ngx-dlssd.so* under ${DLSS_RUNTIME_DIR}")
    endif()
  endif()
  set(SIMOPTICA_DLSS_AVAILABLE ON)
  message(STATUS "SimOptica: DLSS-RR enabled from ${DLSS_SDK_DIR}")
else()
  message(STATUS "SimOptica: DLSS-RR disabled (-DENABLE_DLSS=OFF)")
endif()

# ---------------------------------------------------------------------------
# Optional CUDA Interop (C++ runtime API only; no nvcc device code required)
# ---------------------------------------------------------------------------
set(SIMOPTICA_CUDA_AVAILABLE OFF)
if(ENABLE_CUDA_INTEROP)
  find_package(CUDAToolkit 12.0 REQUIRED)
  set(SIMOPTICA_CUDA_AVAILABLE ON)
  message(STATUS "SimOptica: CUDA interop enabled (CUDA ${CUDAToolkit_VERSION}, include=${CUDAToolkit_INCLUDE_DIRS})")
else()
  message(STATUS "SimOptica: CUDA interop disabled (-DENABLE_CUDA_INTEROP=OFF)")
endif()

# ---------------------------------------------------------------------------
# Vendored MIT/BSD header-only / single-file third-party library target
# ---------------------------------------------------------------------------
add_library(simoptica_third_party STATIC
  src/third_party_impl.cpp
)
target_include_directories(simoptica_third_party PUBLIC
  "${Vulkan_INCLUDE_DIR}"
  "${CMAKE_SOURCE_DIR}/third_party/volk"
  "${CMAKE_SOURCE_DIR}/third_party/vma"
  "${CMAKE_SOURCE_DIR}/third_party/glm"
  "${CMAKE_SOURCE_DIR}/third_party/tinygltf"
  "${CMAKE_SOURCE_DIR}/third_party/nlohmann"
  "${CMAKE_SOURCE_DIR}/third_party/stb"
)
target_compile_definitions(simoptica_third_party PUBLIC
  VK_NO_PROTOTYPES
  GLM_FORCE_RADIANS
  GLM_FORCE_DEPTH_ZERO_TO_ONE
  GLM_ENABLE_EXPERIMENTAL
)
if(WIN32)
  target_compile_definitions(simoptica_third_party PUBLIC
    VK_USE_PLATFORM_WIN32_KHR
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
  )
else()
  target_link_libraries(simoptica_third_party PUBLIC dl)
endif()

# ---------------------------------------------------------------------------
# Core C++ library: simoptica_core
# ---------------------------------------------------------------------------
add_library(simoptica_core STATIC
  src/rhi/backend_runtime.cpp
  src/rhi/buffer.cpp
  src/rhi/image.cpp
  src/rhi/command_ring.cpp
  src/rhi/slang_compiler.cpp
  src/rhi/cuda_interop.cpp
  src/rhi/denoiser.cpp
  src/scene/scene.cpp
  src/pipeline/pbr_pipeline.cpp
  src/renderer.cpp
)
target_include_directories(simoptica_core PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${SLANG_INCLUDE_DIR}"
)
target_link_libraries(simoptica_core PUBLIC
  simoptica_third_party
  "${SLANG_LIBRARY}"
)
target_compile_definitions(simoptica_core PUBLIC
  SIMOPTICA_VERSION_STRING="${PROJECT_VERSION}"
  SIMOPTICA_DEFAULT_SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders"
  SIMOPTICA_ENABLE_DLSS=$<BOOL:${SIMOPTICA_DLSS_AVAILABLE}>
  SIMOPTICA_ENABLE_CUDA_INTEROP=$<BOOL:${SIMOPTICA_CUDA_AVAILABLE}>
)
if(MSVC)
  target_compile_options(simoptica_core PRIVATE /W4 /EHsc /bigobj)
else()
  target_compile_options(simoptica_core PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
endif()

if(SIMOPTICA_DLSS_AVAILABLE)
  target_include_directories(simoptica_core PUBLIC "${DLSS_SDK_DIR}/include")
  if(WIN32)
    target_link_libraries(simoptica_core PUBLIC
      $<$<CONFIG:Debug>:${DLSS_NGX_LIB_DBG}>
      $<$<NOT:$<CONFIG:Debug>>:${DLSS_NGX_LIB_REL}>
    )
  else()
    target_link_libraries(simoptica_core PUBLIC "${DLSS_NGX_LIB_REL}" dl)
  endif()
endif()

if(SIMOPTICA_CUDA_AVAILABLE)
  target_link_libraries(simoptica_core PUBLIC CUDA::cudart)
endif()

# ---------------------------------------------------------------------------
# Python extension module: simoptica
# ---------------------------------------------------------------------------
if(BUILD_PYTHON_MODULE)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)

  if(SIMOPTICA_PYBIND11_DIR AND EXISTS "${SIMOPTICA_PYBIND11_DIR}/CMakeLists.txt")
    add_subdirectory("${SIMOPTICA_PYBIND11_DIR}" "${CMAKE_BINARY_DIR}/_deps/pybind11" EXCLUDE_FROM_ALL)
  elseif(DEFINED FETCHCONTENT_SOURCE_DIR_PYBIND11 AND EXISTS "${FETCHCONTENT_SOURCE_DIR_PYBIND11}/CMakeLists.txt")
    add_subdirectory("${FETCHCONTENT_SOURCE_DIR_PYBIND11}" "${CMAKE_BINARY_DIR}/_deps/pybind11" EXCLUDE_FROM_ALL)
  else()
    find_package(pybind11 CONFIG REQUIRED)
  endif()

  pybind11_add_module(simoptica MODULE src/pybind/simoptica_module.cpp)
  target_link_libraries(simoptica PRIVATE simoptica_core)
  set_target_properties(simoptica PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${SIMOPTICA_OUTPUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${SIMOPTICA_OUTPUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${SIMOPTICA_OUTPUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${SIMOPTICA_OUTPUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${SIMOPTICA_OUTPUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${SIMOPTICA_OUTPUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${SIMOPTICA_OUTPUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${SIMOPTICA_OUTPUT_DIR}"
  )
  if(UNIX AND NOT APPLE)
    set_target_properties(simoptica PROPERTIES
      SKIP_BUILD_RPATH ON
      BUILD_RPATH_USE_ORIGIN ON
      INSTALL_RPATH "$ORIGIN"
    )
    target_link_options(simoptica PRIVATE "-Wl,-rpath,$ORIGIN")
  endif()

  # Package shaders and license/notice metadata beside the module for relocatability.
  # Use an ALL custom target so incremental shader-only edits always refresh output shaders.
  add_custom_target(simoptica_sync_runtime_files ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:simoptica>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/shaders" "$<TARGET_FILE_DIR:simoptica>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/LICENSE" "$<TARGET_FILE_DIR:simoptica>/LICENSE"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/NOTICE" "$<TARGET_FILE_DIR:simoptica>/NOTICE"
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:simoptica>/third_party/volk"
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:simoptica>/third_party/vma"
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:simoptica>/third_party/glm"
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:simoptica>/third_party/tinygltf"
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:simoptica>/third_party/nlohmann"
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:simoptica>/third_party/stb"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/third_party/volk/LICENSE.md" "$<TARGET_FILE_DIR:simoptica>/third_party/volk/LICENSE.md"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/third_party/vma/LICENSE.txt" "$<TARGET_FILE_DIR:simoptica>/third_party/vma/LICENSE.txt"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/third_party/glm/LICENSE.txt" "$<TARGET_FILE_DIR:simoptica>/third_party/glm/LICENSE.txt"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/third_party/tinygltf/LICENSE" "$<TARGET_FILE_DIR:simoptica>/third_party/tinygltf/LICENSE"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/third_party/nlohmann/LICENSE.MIT" "$<TARGET_FILE_DIR:simoptica>/third_party/nlohmann/LICENSE.MIT"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/third_party/stb/LICENSE" "$<TARGET_FILE_DIR:simoptica>/third_party/stb/LICENSE"
    DEPENDS simoptica
    COMMENT "Syncing SimOptica shaders and license notices beside module"
  )
  add_custom_command(TARGET simoptica POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/shaders" "$<TARGET_FILE_DIR:simoptica>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/LICENSE" "$<TARGET_FILE_DIR:simoptica>/LICENSE"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/NOTICE" "$<TARGET_FILE_DIR:simoptica>/NOTICE"
  )

  # Copy runtime DLLs / shared libraries next to module so no PATH/LD_LIBRARY_PATH hacks are needed
  if(WIN32)
    if(EXISTS "${SLANG_ROOT}/Bin/slang.dll")
      add_custom_command(TARGET simoptica POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SLANG_ROOT}/Bin/slang.dll" "$<TARGET_FILE_DIR:simoptica>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SLANG_ROOT}/Bin/slang-compiler.dll" "$<TARGET_FILE_DIR:simoptica>"
      )
    elseif(EXISTS "${SLANG_ROOT}/bin/slang.dll")
      add_custom_command(TARGET simoptica POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SLANG_ROOT}/bin/slang.dll" "$<TARGET_FILE_DIR:simoptica>"
      )
    endif()
    if(SIMOPTICA_DLSS_AVAILABLE)
      add_custom_command(TARGET simoptica POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DLSS_RUNTIME_DIR}/nvngx_dlssd.dll" "$<TARGET_FILE_DIR:simoptica>"
      )
    endif()
  elseif(UNIX AND NOT APPLE)
    if(SLANG_ROOT AND EXISTS "${SLANG_ROOT}/lib")
      file(GLOB _slang_sos "${SLANG_ROOT}/lib/libslang.so*" "${SLANG_ROOT}/lib/libslang-compiler.so*")
      foreach(_so ${_slang_sos})
        add_custom_command(TARGET simoptica POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_so}" "$<TARGET_FILE_DIR:simoptica>"
        )
      endforeach()
    endif()
    if(SIMOPTICA_DLSS_AVAILABLE)
      file(GLOB _dlssd_sos "${DLSS_RUNTIME_DIR}/libnvidia-ngx-dlssd.so*")
      foreach(_so ${_dlssd_sos})
        add_custom_command(TARGET simoptica POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_so}" "$<TARGET_FILE_DIR:simoptica>"
        )
      endforeach()
    endif()
  endif()
endif()
