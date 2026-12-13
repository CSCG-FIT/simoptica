// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <volk.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "simoptica/rhi/backend_runtime.hpp"
#include "simoptica/rhi/buffer.hpp"
#include "simoptica/rhi/image.hpp"
#include "simoptica/scene/scene.hpp"
#include "simoptica/scene_types.hpp"

namespace simoptica::pipeline {

struct ViewBindings {
  const rhi::Buffer* cam_ubo = nullptr;
  const rhi::Buffer* inst_prev_ssbo = nullptr;
  const rhi::Image2D* radiance_hdr = nullptr;
  const rhi::Image2D* denoised_hdr = nullptr;
  const rhi::Image2D* diffuse_albedo = nullptr;
  const rhi::Image2D* specular_albedo = nullptr;
  const rhi::Image2D* normal_roughness = nullptr;
  const rhi::Image2D* depth = nullptr;
  const rhi::Image2D* motion_vectors = nullptr;
  const rhi::Image2D* specular_hit_dist = nullptr;
  const rhi::Image2D* visibility = nullptr;
  const rhi::Buffer* compact_material = nullptr;
  const rhi::Buffer* exception_queue = nullptr;
  const rhi::Image2D* aov_material = nullptr;
  const rhi::Image2D* aov_irradiance = nullptr;
  VkBuffer output_rgb8 = VK_NULL_HANDLE;
  const rhi::Buffer* response_lut = nullptr;
  const rhi::Buffer* tonemap_ubo = nullptr;
  const rhi::Buffer* indirect_dispatch = nullptr;
  const rhi::Image2D* aov_base_color = nullptr;
};

// Fixed-order 5-Pass PBR Compute/RayQuery PipelineExecutor (Spec 4 §5.2).
// Explicitly owns Set 0 (Scene) and Set 1 (Per-View) layouts and pipelines.
class PbrPipelineExecutor {
 public:
  PbrPipelineExecutor(std::shared_ptr<rhi::BackendRuntime> rt, std::string shader_dir);
  ~PbrPipelineExecutor() noexcept;

  PbrPipelineExecutor(const PbrPipelineExecutor&) = delete;
  PbrPipelineExecutor& operator=(const PbrPipelineExecutor&) = delete;

  void ensure_ready(uint32_t max_views);

  void update_scene_descriptors(const scene::SceneManager& scene, const rhi::Buffer& globals_ubo);
  void update_view_descriptors(uint32_t view_slot, const ViewBindings& vb);

  void record_pass_primary(VkCommandBuffer cmd, uint32_t view_slot, uint32_t width, uint32_t height);
  void record_pass_direct(VkCommandBuffer cmd, uint32_t view_slot, uint32_t width, uint32_t height);
  void record_pass_indirect(VkCommandBuffer cmd,
                            uint32_t view_slot,
                            uint32_t width,
                            uint32_t height,
                            VkBuffer indirect_dispatch_buf);
  void record_pass_indirect_rt(VkCommandBuffer cmd, uint32_t view_slot, uint32_t width, uint32_t height);
  void record_pass_post(VkCommandBuffer cmd, uint32_t view_slot, uint32_t width, uint32_t height);

 private:
  void ensure_rt_pipeline_ready();
  void destroy_all() noexcept;

  std::shared_ptr<rhi::BackendRuntime> rt_;
  std::string shader_dir_;

  VkDescriptorSetLayout scene_dsl_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout view_dsl_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;

  VkPipeline pipe_primary_ = VK_NULL_HANDLE;
  VkPipeline pipe_direct_ = VK_NULL_HANDLE;
  VkPipeline pipe_indirect_ = VK_NULL_HANDLE;
  VkPipeline pipe_prep_exc_ = VK_NULL_HANDLE;
  VkPipeline pipe_exception_ = VK_NULL_HANDLE;
  VkPipeline pipe_post_ = VK_NULL_HANDLE;

  // Minimal VK_KHR_ray_tracing_pipeline A/B state (lazily created only if requested)
  VkPipeline pipe_rt_indirect_ = VK_NULL_HANDLE;
  rhi::Buffer sbt_buf_;
  VkStridedDeviceAddressRegionKHR sbt_rgen_{};
  VkStridedDeviceAddressRegionKHR sbt_miss_{};
  VkStridedDeviceAddressRegionKHR sbt_hit_{};
  VkStridedDeviceAddressRegionKHR sbt_call_{};

  VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet scene_ds_ = VK_NULL_HANDLE;
  std::vector<VkDescriptorSet> view_ds_;
};

}  // namespace simoptica::pipeline
