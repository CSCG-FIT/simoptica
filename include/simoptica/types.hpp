// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace simoptica {

// ---------------------------------------------------------------------------
// 64-bit generational handles (upper 32 bits = generation, lower 32 bits = slot)
// ---------------------------------------------------------------------------
template <typename Tag>
struct Handle {
  uint64_t value = 0;

  constexpr Handle() = default;
  constexpr explicit Handle(uint64_t raw) : value(raw) {}
  static constexpr Handle make(uint32_t slot, uint32_t generation) {
    return Handle{(static_cast<uint64_t>(generation) << 32) | static_cast<uint64_t>(slot)};
  }

  constexpr uint32_t slot() const { return static_cast<uint32_t>(value & 0xFFFFFFFFu); }
  constexpr uint32_t generation() const { return static_cast<uint32_t>(value >> 32); }
  constexpr bool valid() const { return value != 0; }
  constexpr explicit operator bool() const { return valid(); }
  constexpr bool operator==(const Handle&) const = default;
};

struct MeshTag {};
struct InstanceTag {};
struct TextureTag {};
struct MaterialTag {};

using MeshId = Handle<MeshTag>;
using InstanceId = Handle<InstanceTag>;
using TextureId = Handle<TextureTag>;
using MaterialId = Handle<MaterialTag>;

// ---------------------------------------------------------------------------
// Configuration & Budgets
// ---------------------------------------------------------------------------
enum class DenoiserMode : uint32_t {
  Off = 0,
  DlssRayReconstruction = 1,
};

enum class MissingNormalMode : uint32_t {
  CreaseSmooth = 0,
  Flat = 1,
  Smooth = 2,
};

struct RendererConfig {
  int32_t cuda_device = -1;  // -1 = auto-select first discrete Vulkan RT GPU (or CUDA device 0)
  uint32_t width = 1280;
  uint32_t height = 720;
  // Session-wide denoiser gate: Off disables denoising for all calls regardless of RenderBudget;
  // DlssRayReconstruction enables DLSS-RR when requested by RenderBudget::denoiser.
  DenoiserMode denoiser = DenoiserMode::DlssRayReconstruction;
  bool require_dlss = false;  // When true, fail explicitly if DLSS-RR is requested/configured but unavailable
  bool enable_validation = false;
  bool enable_cuda_interop = false;
  MissingNormalMode missing_normal_mode = MissingNormalMode::CreaseSmooth;
  float missing_normal_crease_deg = 40.0f;
  std::string shader_dir;
  std::string pipeline_cache_dir;
  std::string ngx_data_dir;
};

struct CameraSpec {
  std::string camera_id = "cam0";
  uint32_t width = 1280;
  uint32_t height = 720;
  float fx = 900.0f;
  float fy = 900.0f;
  float cx = 640.0f;
  float cy = 360.0f;
  float skew = 0.0f;
  float near_plane = 0.02f;
  float far_plane = 100.0f;
  std::array<float, 16> world_from_camera = {
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
  };
  bool reset_history = false;
  std::vector<uint8_t> response_lut;  // optional 256*3 = 768 bytes per-camera sRGB LUT
};

struct RenderBudget {
  uint32_t direct_samples = 1;
  uint32_t indirect_samples = 4;
  uint32_t max_surface_index = 1;    // 1 = primary x0 + secondary x1 (with NEE); supports 32+
  uint32_t max_diffuse_bounces = 2;  // Opaque diffuse bounce cap (0 = follow max_surface_index)
  DenoiserMode denoiser = DenoiserMode::DlssRayReconstruction;
  uint32_t seed_salt = 0;
  bool enable_jitter = false;
  bool use_rt_pipeline_indirect = false;  // M1 A/B toggle: Compute RayQuery (default) vs VK_KHR_ray_tracing_pipeline
};

struct RenderTicket {
  uint64_t renderer_id = 0;
  uint64_t ticket_id = 0;
  uint64_t timeline_value = 0;
  uint32_t view_count = 0;
  std::vector<uint32_t> widths;
  std::vector<uint32_t> heights;
  std::vector<std::string> aovs;
  bool active = false;
};

struct SubmitTimingBreakdown {
  double prepare_ms = 0.0;
  double record_pre_ngx_ms = 0.0;
  double ngx_evaluate_cpu_ms = 0.0;
  double record_post_ngx_ms = 0.0;
  double queue_submit_ms = 0.0;
  double gpu_wait_ms = 0.0;
  double readback_copy_ms = 0.0;
  double total_ms = 0.0;
  uint32_t view_count = 0;
  bool dlss_executed = false;
};

struct RendererStats {
  uint64_t output_frames = 0;
  uint64_t path_samples = 0;
  uint64_t dlss_evaluations = 0;
  uint64_t history_commits = 0;
  uint64_t dynamic_blas_refits = 0;
  uint64_t dynamic_blas_builds = 0;
};

struct DeviceInfo {
  std::string device_name;
  std::string driver_version;
  std::string gpu_uuid_hex;
  uint32_t api_version = 0;
  bool has_ray_query = false;
  bool has_ray_tracing_pipeline = false;
  bool has_cuda_interop = false;
  bool has_dlss_rr = false;
  std::string dlss_status;
  bool validation_enabled = false;
  bool sync_validation_enabled = false;
  uint64_t validation_error_count = 0;
};

}  // namespace simoptica
