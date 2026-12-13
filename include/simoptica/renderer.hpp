// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <volk.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "simoptica/pipeline/pbr_pipeline.hpp"
#include "simoptica/rhi/backend_runtime.hpp"
#include "simoptica/rhi/buffer.hpp"
#include "simoptica/rhi/command_ring.hpp"
#include "simoptica/rhi/cuda_interop.hpp"
#include "simoptica/rhi/denoiser.hpp"
#include "simoptica/rhi/image.hpp"
#include "simoptica/scene/scene.hpp"
#include "simoptica/scene_types.hpp"
#include "simoptica/types.hpp"

namespace simoptica {

struct CameraSpecKey {
  uint32_t width = 0;
  uint32_t height = 0;
  float fx = 0.0f;
  float fy = 0.0f;
  float cx = 0.0f;
  float cy = 0.0f;
  float skew = 0.0f;
  float near_plane = 0.0f;
  float far_plane = 0.0f;

  bool operator==(const CameraSpecKey&) const = default;
  static CameraSpecKey from_spec(const CameraSpec& c) {
    return {c.width, c.height, c.fx, c.fy, c.cx, c.cy, c.skew, c.near_plane, c.far_plane};
  }
};

struct ProbeBatchResult {
  std::vector<std::vector<uint8_t>> rgb_images;
  uint32_t width = 0;
  uint32_t height = 0;
  SubmitTimingBreakdown timing;
  uint64_t timeline_value = 0;
};

struct AovBuffer {
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t channels = 0;
  std::vector<float> data;
};

struct RenderBatchResult {
  std::vector<std::vector<uint8_t>> rgb_images;
  std::vector<uint32_t> widths;
  std::vector<uint32_t> heights;
  std::vector<std::unordered_map<std::string, AovBuffer>> aovs;
  SubmitTimingBreakdown timing;
  uint64_t timeline_value = 0;
};

struct CollectBatchResult {
  std::vector<std::unordered_map<std::string, AovBuffer>> aovs;
  SubmitTimingBreakdown timing;
  uint64_t timeline_value = 0;
  bool completed = false;
};

struct CudaViewLease {
  std::shared_ptr<rhi::CudaExportBuffer> buffer;
  std::shared_ptr<rhi::CudaExternalTimelineSemaphore> timeline_sem;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t channels = 3;
  uint64_t timeline_value = 0;

  void sync_on_stream(void* cuda_stream) const;
};

class Renderer {
 public:
  explicit Renderer(const RendererConfig& config = {});
  ~Renderer() noexcept;

  Renderer(const Renderer&) = delete;
  Renderer& operator=(const Renderer&) = delete;

  void close();
  bool is_closed() const;

  DeviceInfo device_info() const;
  RendererStats stats() const;
  void reset_stats();
  void reset_history(const std::string& camera_id = "");
  uint64_t camera_history_frames(const std::string& camera_id) const;
  void wait_idle();

  // Scene asset & instance API (Spec 5)
  TextureId create_texture(const uint8_t* pixels, uint32_t w, uint32_t h, uint32_t ch, bool srgb = true);
  void update_texture(TextureId id, const uint8_t* pixels, uint32_t w, uint32_t h, uint32_t ch);
  void destroy_texture(TextureId id);

  MaterialId create_material(const MaterialSpec& spec);
  void update_material(MaterialId id, const MaterialSpec& spec);
  void destroy_material(MaterialId id);

  std::vector<MeshId> load_glb(const std::string& path);
  MeshId add_mesh(const std::vector<GpuVertex>& vertices,
                  const std::vector<uint32_t>& indices,
                  MaterialId material_id,
                  bool dynamic = false);
  void update_mesh_vertices(MeshId id, const float* positions, const float* normals, uint32_t count);
  void update_mesh_geometry(MeshId id,
                            const float* positions,
                            uint32_t vertex_count,
                            const uint32_t* indices,
                            uint32_t active_triangle_count,
                            const float* normals = nullptr,
                            bool topology_changed = true);
  void remove_mesh(MeshId id);

  InstanceId add_instance(MeshId mesh_id, const std::array<float, 16>& model_col_major, bool visible = true);
  void set_instance_transforms(const std::vector<InstanceId>& handles,
                               const std::vector<std::array<float, 16>>& matrices_col_major);
  void set_instance_visible(InstanceId id, bool visible);
  void remove_instance(InstanceId id);

  void set_lights(const std::vector<LightSpec>& lights);
  void set_environment(const EnvironmentSpec& env);
  void set_tonemap(const TonemapSpec& tm);
  void clear_scene();

  // Full 5-Pass PBR multi-view rendering (supports mixed resolutions, GPU LUT, and AOVs)
  RenderBatchResult render_views(const std::vector<CameraSpec>& views,
                                 const RenderBudget& budget,
                                 const std::vector<std::string>& aovs = {});

  // Direct write into caller-owned contiguous (H, W, 3) uint8 buffers (avoids intermediate host RGB allocation)
  CollectBatchResult render_views_into(const std::vector<CameraSpec>& views,
                                       const std::vector<uint8_t*>& out_rgb_ptrs,
                                       const std::vector<size_t>& out_rgb_byte_sizes,
                                       const RenderBudget& budget,
                                       const std::vector<std::string>& aovs = {});

  // Async submission / collection / cancellation (Spec 3 §4.2 & Spec 5 §6.1)
  RenderTicket submit_views(const std::vector<CameraSpec>& views,
                            const RenderBudget& budget,
                            const std::vector<std::string>& aovs = {});
  CollectBatchResult collect_into(RenderTicket& ticket,
                                  const std::vector<uint8_t*>& out_rgb_ptrs,
                                  const std::vector<size_t>& out_rgb_byte_sizes,
                                  int64_t timeout_ms = -1);
  void cancel_pending();
  bool has_pending_ticket() const;
  uint64_t renderer_id() const { return renderer_id_; }

  // M0 probe retained for regression testing
  ProbeBatchResult run_m0_probe(const std::vector<CameraSpec>& views,
                                const RenderBudget& budget,
                                uint32_t frame_index = 0);

  CudaViewLease export_cuda_view(uint32_t view_index, uint64_t cuda_stream_handle = 0);

 private:
  enum class State { Open, Closing, Closed, Faulted };

  struct CameraSlot {
    CameraSpecKey spec_key{};
    uint64_t history_frames = 0;
    bool needs_reset = true;

    // Per-camera previous frame state for exact motion vectors & topology/vertex invalidation
    std::array<float, 16> prev_clip_from_world{};
    bool has_prev_camera = false;
    std::unordered_map<uint64_t, std::array<float, 16>> prev_instance_models;
    std::unordered_map<uint32_t, uint64_t> prev_mesh_topology_rev;
    std::unordered_map<uint32_t, uint64_t> prev_mesh_vertex_rev;

    rhi::Image2D color_hdr;
    rhi::Image2D denoised_hdr;
    rhi::Image2D diffuse_albedo;
    rhi::Image2D specular_albedo;
    rhi::Image2D normal_roughness;
    rhi::Image2D depth;
    rhi::Image2D motion_vectors;
    rhi::Image2D specular_hit_dist;
    rhi::Image2D visibility;
    rhi::Image2D aov_material;
    rhi::Image2D aov_irradiance;
    rhi::Image2D aov_base_color;

    rhi::Buffer compact_material;
    rhi::Buffer exception_queue;
    rhi::Buffer indirect_dispatch;
    rhi::Buffer cam_ubo;
    rhi::Buffer tonemap_ubo;
    rhi::Buffer response_lut_buf;
    rhi::Buffer inst_prev_ssbo;
    uint32_t inst_prev_capacity = 0;

    std::unique_ptr<rhi::IDenoiser> denoiser;
  };

  struct ProbePipelines {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline synth_pipeline = VK_NULL_HANDLE;
    VkPipeline pack_pipeline = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> desc_sets;
  };

  struct PendingAovRead {
    uint32_t out_index = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    std::string name;
    uint32_t channels = 4;
    bool is_f32 = false;
    rhi::Buffer staging;
  };

  struct PendingRgbStaging {
    uint32_t out_index = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    VkDeviceSize byte_size = 0;
    bool uses_shared_staging = false;
    uint32_t shared_slot_k = 0;
    rhi::Buffer owned_staging;
  };

  struct PendingAsyncBatch {
    uint64_t renderer_id = 0;
    uint64_t ticket_id = 0;
    uint64_t timeline_value = 0;
    uint32_t view_count = 0;
    std::vector<uint32_t> widths;
    std::vector<uint32_t> heights;
    std::vector<std::string> aovs;
    std::vector<PendingRgbStaging> rgb_reads;
    std::vector<PendingAovRead> aov_reads;
    SubmitTimingBreakdown timing{};
    std::chrono::steady_clock::time_point start_time{};
    std::chrono::steady_clock::time_point submit_time{};
  };

  void ensure_open_locked() const;
  void cancel_pending_locked(bool noexcept_mode);
  void destroy_probe_pipelines(ProbePipelines& p) noexcept;
  void ensure_probe_pipelines(uint32_t view_count);
  void ensure_output_buffers(uint32_t view_count, uint32_t width, uint32_t height);
  void close_locked(bool noexcept_mode);
  RenderTicket submit_views_locked(const std::vector<CameraSpec>& views,
                                   const RenderBudget& budget,
                                   const std::vector<std::string>& aovs);
  void submit_same_size_group_locked(const std::vector<CameraSpec>& views,
                                     const std::vector<uint32_t>& out_indices,
                                     const RenderBudget& budget,
                                     const std::vector<std::string>& aovs,
                                     bool use_owned_staging,
                                     PendingAsyncBatch& batch);
  CollectBatchResult collect_into_locked(RenderTicket& ticket,
                                         const std::vector<uint8_t*>& out_rgb_ptrs,
                                         const std::vector<size_t>& out_rgb_byte_sizes,
                                         int64_t timeout_ms);

  RendererConfig config_;
  std::string effective_shader_dir_;
  mutable std::mutex api_mutex_;
  State state_ = State::Open;

  std::shared_ptr<rhi::BackendRuntime> rt_;
  std::unique_ptr<rhi::CommandRing> ring_;
  std::shared_ptr<rhi::CudaExternalTimelineSemaphore> cuda_ext_sem_;

  std::unique_ptr<scene::SceneManager> scene_;
  std::unique_ptr<pipeline::PbrPipelineExecutor> pbr_exec_;
  rhi::Buffer scene_globals_ubo_;

  std::unordered_map<std::string, std::unique_ptr<CameraSlot>> camera_slots_;
  ProbePipelines probe_;

  uint32_t output_view_count_ = 0;
  uint32_t output_width_ = 0;
  uint32_t output_height_ = 0;
  std::vector<rhi::Buffer> output_rgb_vma_;
  std::vector<std::shared_ptr<rhi::CudaExportBuffer>> output_rgb_cuda_;
  std::vector<rhi::Buffer> staging_rgb_;
  std::vector<CudaViewLease> last_batch_cuda_views_;  // indexed by original batch view order (Codex M1 #9)
  uint64_t last_probe_timeline_ = 0;
  uint32_t render_frame_counter_ = 0;
  uint64_t renderer_id_ = 0;
  uint64_t next_ticket_id_ = 1;
  std::unique_ptr<PendingAsyncBatch> pending_ticket_;

  RendererStats stats_{};
};

}  // namespace simoptica
