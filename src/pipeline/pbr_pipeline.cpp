// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#include "simoptica/pipeline/pbr_pipeline.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

#include "simoptica/rhi/slang_compiler.hpp"
#include "simoptica/rhi/vk_check.hpp"

namespace simoptica::pipeline {

namespace {

VkPipeline create_compute_pipe(const rhi::BackendRuntime& rt,
                               VkPipelineLayout layout,
                               const std::vector<uint32_t>& spirv) {
  VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  sm_ci.codeSize = spirv.size() * sizeof(uint32_t);
  sm_ci.pCode = spirv.data();
  VkShaderModule mod = VK_NULL_HANDLE;
  SIMOPTICA_VK_CHECK(rt.vk().vkCreateShaderModule(rt.device(), &sm_ci, nullptr, &mod));

  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.layout = layout;
  ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  ci.stage.module = mod;
  ci.stage.pName = "main";

  VkPipeline pipe = VK_NULL_HANDLE;
  VkResult res = rt.vk().vkCreateComputePipelines(
      rt.device(), rt.pipeline_cache(), 1, &ci, nullptr, &pipe);
  rt.vk().vkDestroyShaderModule(rt.device(), mod, nullptr);
  SIMOPTICA_VK_CHECK(res);
  return pipe;
}

}  // namespace

PbrPipelineExecutor::PbrPipelineExecutor(std::shared_ptr<rhi::BackendRuntime> rt, std::string shader_dir)
    : rt_(std::move(rt)), shader_dir_(std::move(shader_dir)) {}

PbrPipelineExecutor::~PbrPipelineExecutor() noexcept { destroy_all(); }

void PbrPipelineExecutor::destroy_all() noexcept {
  if (!rt_) return;
  VkDevice dev = rt_->device();
  const auto& vk = rt_->vk();
  if (desc_pool_ != VK_NULL_HANDLE) {
    vk.vkDestroyDescriptorPool(dev, desc_pool_, nullptr);
    desc_pool_ = VK_NULL_HANDLE;
  }
  scene_ds_ = VK_NULL_HANDLE;
  view_ds_.clear();

  auto kill_pipe = [&](VkPipeline& p) {
    if (p != VK_NULL_HANDLE) {
      vk.vkDestroyPipeline(dev, p, nullptr);
      p = VK_NULL_HANDLE;
    }
  };
  kill_pipe(pipe_primary_);
  kill_pipe(pipe_direct_);
  kill_pipe(pipe_indirect_);
  kill_pipe(pipe_prep_exc_);
  kill_pipe(pipe_exception_);
  kill_pipe(pipe_post_);
  kill_pipe(pipe_rt_indirect_);
  sbt_buf_.reset();
  sbt_rgen_ = {};
  sbt_miss_ = {};
  sbt_hit_ = {};
  sbt_call_ = {};

  if (layout_ != VK_NULL_HANDLE) {
    vk.vkDestroyPipelineLayout(dev, layout_, nullptr);
    layout_ = VK_NULL_HANDLE;
  }
  if (scene_dsl_ != VK_NULL_HANDLE) {
    vk.vkDestroyDescriptorSetLayout(dev, scene_dsl_, nullptr);
    scene_dsl_ = VK_NULL_HANDLE;
  }
  if (view_dsl_ != VK_NULL_HANDLE) {
    vk.vkDestroyDescriptorSetLayout(dev, view_dsl_, nullptr);
    view_dsl_ = VK_NULL_HANDLE;
  }
}

void PbrPipelineExecutor::ensure_ready(uint32_t max_views) {
  VkDevice dev = rt_->device();
  const auto& vk = rt_->vk();

  if (pipe_primary_ == VK_NULL_HANDLE) {
    try {
      VkShaderStageFlags stage_flags = VK_SHADER_STAGE_COMPUTE_BIT;
      if (rt_->has_ray_tracing_pipeline()) {
        stage_flags |= VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
                       VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR;
      }

      // Set 0: Scene bindings
      VkDescriptorSetLayoutBinding s_bind[6]{};
      s_bind[0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, stage_flags, nullptr};
      s_bind[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stage_flags, nullptr};
      s_bind[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stage_flags, nullptr};
      s_bind[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stage_flags, nullptr};
      s_bind[4] = {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, stage_flags, nullptr};
      s_bind[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, scene::SceneManager::kMaxBindlessTextures,
                   stage_flags, nullptr};

      VkDescriptorSetLayoutCreateInfo sdsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
      sdsl_ci.bindingCount = 6;
      sdsl_ci.pBindings = s_bind;
      SIMOPTICA_VK_CHECK(vk.vkCreateDescriptorSetLayout(dev, &sdsl_ci, nullptr, &scene_dsl_));

      // Set 1: Per-view bindings (0..19)
      VkDescriptorSetLayoutBinding v_bind[20]{};
      v_bind[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, stage_flags, nullptr};
      v_bind[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stage_flags, nullptr};
      for (uint32_t i = 2; i <= 10; ++i) {
        v_bind[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, stage_flags, nullptr};
      }
      v_bind[11] = {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stage_flags, nullptr};
      v_bind[12] = {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stage_flags, nullptr};
      v_bind[13] = {13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, stage_flags, nullptr};
      v_bind[14] = {14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, stage_flags, nullptr};
      v_bind[15] = {15, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stage_flags, nullptr};
      v_bind[16] = {16, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stage_flags, nullptr};
      v_bind[17] = {17, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, stage_flags, nullptr};
      v_bind[18] = {18, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stage_flags, nullptr};
      v_bind[19] = {19, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, stage_flags, nullptr};

      VkDescriptorSetLayoutCreateInfo vdsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
      vdsl_ci.bindingCount = 20;
      vdsl_ci.pBindings = v_bind;
      SIMOPTICA_VK_CHECK(vk.vkCreateDescriptorSetLayout(dev, &vdsl_ci, nullptr, &view_dsl_));

      VkDescriptorSetLayout set_layouts[2] = {scene_dsl_, view_dsl_};
      VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
      pl_ci.setLayoutCount = 2;
      pl_ci.pSetLayouts = set_layouts;
      SIMOPTICA_VK_CHECK(vk.vkCreatePipelineLayout(dev, &pl_ci, nullptr, &layout_));

      auto spv_primary = rt_->slang().compile_spirv({"pass_primary.slang", "pass_primary", {}, shader_dir_});
      auto spv_direct = rt_->slang().compile_spirv({"pass_direct.slang", "pass_direct", {}, shader_dir_});
      auto spv_indirect = rt_->slang().compile_spirv({"pass_indirect.slang", "pass_indirect_regular", {}, shader_dir_});
      auto spv_prep = rt_->slang().compile_spirv({"pass_indirect.slang", "prepare_exception_dispatch", {}, shader_dir_});
      auto spv_exc = rt_->slang().compile_spirv({"pass_indirect.slang", "pass_exception_trace", {}, shader_dir_});
      auto spv_post = rt_->slang().compile_spirv({"pass_post.slang", "pass_post_pack_rgb8", {}, shader_dir_});

      pipe_primary_ = create_compute_pipe(*rt_, layout_, spv_primary);
      pipe_direct_ = create_compute_pipe(*rt_, layout_, spv_direct);
      pipe_indirect_ = create_compute_pipe(*rt_, layout_, spv_indirect);
      pipe_prep_exc_ = create_compute_pipe(*rt_, layout_, spv_prep);
      pipe_exception_ = create_compute_pipe(*rt_, layout_, spv_exc);
      pipe_post_ = create_compute_pipe(*rt_, layout_, spv_post);
    } catch (...) {
      destroy_all();
      throw;
    }
  }

  if (view_ds_.size() < max_views) {
    rt_->wait_idle();
    if (desc_pool_ != VK_NULL_HANDLE) {
      vk.vkDestroyDescriptorPool(dev, desc_pool_, nullptr);
      desc_pool_ = VK_NULL_HANDLE;
    }
    view_ds_.clear();
    scene_ds_ = VK_NULL_HANDLE;

    const uint32_t alloc_views = std::max(max_views, 4u);
    VkDescriptorPoolSize pool_sizes[5]{};
    pool_sizes[0] = {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1};
    pool_sizes[1] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, scene::SceneManager::kMaxBindlessTextures};
    pool_sizes[2] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 + alloc_views * 2u};
    pool_sizes[3] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 + alloc_views * 6u};
    pool_sizes[4] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, alloc_views * 12u};

    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = 1 + alloc_views;
    pool_ci.poolSizeCount = 5;
    pool_ci.pPoolSizes = pool_sizes;
    SIMOPTICA_VK_CHECK(vk.vkCreateDescriptorPool(dev, &pool_ci, nullptr, &desc_pool_));

    VkDescriptorSetAllocateInfo sai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    sai.descriptorPool = desc_pool_;
    sai.descriptorSetCount = 1;
    sai.pSetLayouts = &scene_dsl_;
    SIMOPTICA_VK_CHECK(vk.vkAllocateDescriptorSets(dev, &sai, &scene_ds_));

    std::vector<VkDescriptorSetLayout> v_layouts(alloc_views, view_dsl_);
    VkDescriptorSetAllocateInfo vai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    vai.descriptorPool = desc_pool_;
    vai.descriptorSetCount = alloc_views;
    vai.pSetLayouts = v_layouts.data();
    view_ds_.resize(alloc_views);
    SIMOPTICA_VK_CHECK(vk.vkAllocateDescriptorSets(dev, &vai, view_ds_.data()));
  }
}

void PbrPipelineExecutor::update_scene_descriptors(
    const scene::SceneManager& scene, const rhi::Buffer& globals_ubo) {
  VkAccelerationStructureKHR tlas = scene.tlas();
  VkWriteDescriptorSetAccelerationStructureKHR as_write{
      VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
  as_write.accelerationStructureCount = 1;
  as_write.pAccelerationStructures = &tlas;

  VkDescriptorBufferInfo inst_bi{scene.instance_buffer(), 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo mat_bi{scene.material_buffer(), 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo light_bi{scene.light_buffer(), 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo glob_bi{globals_ubo.handle(), 0, VK_WHOLE_SIZE};
  const auto& tex_infos = scene.bindless_texture_infos();

  VkWriteDescriptorSet writes[6]{};
  writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  writes[0].pNext = &as_write;
  writes[0].dstSet = scene_ds_;
  writes[0].dstBinding = 0;
  writes[0].descriptorCount = 1;
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;

  writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds_, 1, 0, 1,
               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &inst_bi, nullptr};
  writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds_, 2, 0, 1,
               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &mat_bi, nullptr};
  writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds_, 3, 0, 1,
               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &light_bi, nullptr};
  writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds_, 4, 0, 1,
               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &glob_bi, nullptr};
  writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds_, 5, 0,
               static_cast<uint32_t>(tex_infos.size()),
               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, tex_infos.data(), nullptr, nullptr};

  rt_->vk().vkUpdateDescriptorSets(rt_->device(), 6, writes, 0, nullptr);
}

void PbrPipelineExecutor::update_view_descriptors(uint32_t view_slot, const ViewBindings& vb) {
  VkDescriptorSet ds = view_ds_[view_slot];
  VkDescriptorBufferInfo cam_bi{vb.cam_ubo->handle(), 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo prev_bi{vb.inst_prev_ssbo->handle(), 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo cm_bi{vb.compact_material->handle(), 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo exc_bi{vb.exception_queue->handle(), 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo out_bi{vb.output_rgb8, 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo lut_bi{vb.response_lut->handle(), 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo tm_bi{vb.tonemap_ubo->handle(), 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo ind_bi{vb.indirect_dispatch->handle(), 0, VK_WHOLE_SIZE};

  VkDescriptorImageInfo imgs[12]{
      {VK_NULL_HANDLE, vb.radiance_hdr->view(), VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, vb.denoised_hdr->view(), VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, vb.diffuse_albedo->view(), VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, vb.specular_albedo->view(), VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, vb.normal_roughness->view(), VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, vb.depth->view(), VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, vb.motion_vectors->view(), VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, vb.specular_hit_dist->view(), VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, vb.visibility->view(), VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, vb.aov_material->view(), VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, vb.aov_irradiance->view(), VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, vb.aov_base_color->view(), VK_IMAGE_LAYOUT_GENERAL},
  };

  VkWriteDescriptorSet w[20]{};
  w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &cam_bi, nullptr};
  w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &prev_bi, nullptr};
  for (uint32_t i = 0; i < 9; ++i) {
    w[2 + i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 2 + i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imgs[i], nullptr, nullptr};
  }
  w[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cm_bi, nullptr};
  w[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &exc_bi, nullptr};
  w[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imgs[9], nullptr, nullptr};
  w[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imgs[10], nullptr, nullptr};
  w[15] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 15, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &out_bi, nullptr};
  w[16] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 16, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &lut_bi, nullptr};
  w[17] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 17, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &tm_bi, nullptr};
  w[18] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 18, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ind_bi, nullptr};
  w[19] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 19, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imgs[11], nullptr, nullptr};

  rt_->vk().vkUpdateDescriptorSets(rt_->device(), 20, w, 0, nullptr);
}

void PbrPipelineExecutor::record_pass_primary(
    VkCommandBuffer cmd, uint32_t view_slot, uint32_t width, uint32_t height) {
  const auto& vk = rt_->vk();
  VkDescriptorSet sets[2] = {scene_ds_, view_ds_[view_slot]};
  vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_primary_);
  vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 2, sets, 0, nullptr);
  vk.vkCmdDispatch(cmd, (width + 15u) / 16u, (height + 15u) / 16u, 1u);
}

void PbrPipelineExecutor::record_pass_direct(
    VkCommandBuffer cmd, uint32_t view_slot, uint32_t width, uint32_t height) {
  const auto& vk = rt_->vk();
  VkDescriptorSet sets[2] = {scene_ds_, view_ds_[view_slot]};
  vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_direct_);
  vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 2, sets, 0, nullptr);
  vk.vkCmdDispatch(cmd, (width + 15u) / 16u, (height + 15u) / 16u, 1u);
}

void PbrPipelineExecutor::record_pass_indirect(VkCommandBuffer cmd,
                                               uint32_t view_slot,
                                               uint32_t width,
                                               uint32_t height,
                                               VkBuffer indirect_dispatch_buf) {
  const auto& vk = rt_->vk();
  VkDescriptorSet sets[2] = {scene_ds_, view_ds_[view_slot]};

  // 3a: Regular fused multi-sample GI
  vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_indirect_);
  vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 2, sets, 0, nullptr);
  vk.vkCmdDispatch(cmd, (width + 15u) / 16u, (height + 15u) / 16u, 1u);

  // 3b: Prepare indirect dispatch count from exception_queue[0] -> DispatchIndirect ExceptionFullTrace
  vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_prep_exc_);
  vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 2, sets, 0, nullptr);
  vk.vkCmdDispatch(cmd, 1u, 1u, 1u);

  VkBufferMemoryBarrier2 bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
  bmb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  bmb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
  bmb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
  bmb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
  bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  bmb.buffer = indirect_dispatch_buf;
  bmb.offset = 0;
  bmb.size = 12;
  VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dep.bufferMemoryBarrierCount = 1;
  dep.pBufferMemoryBarriers = &bmb;
  vk.vkCmdPipelineBarrier2(cmd, &dep);

  vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_exception_);
  vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 2, sets, 0, nullptr);
  vk.vkCmdDispatchIndirect(cmd, indirect_dispatch_buf, 0);
}

void PbrPipelineExecutor::ensure_rt_pipeline_ready() {
  if (pipe_rt_indirect_ != VK_NULL_HANDLE) return;
  if (!rt_->has_ray_tracing_pipeline()) {
    throw std::runtime_error("VK_KHR_ray_tracing_pipeline is not supported on this GPU.");
  }

  VkDevice dev = rt_->device();
  const auto& vk = rt_->vk();

  auto make_mod = [&](const std::vector<uint32_t>& spv) -> VkShaderModule {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = spv.size() * sizeof(uint32_t);
    ci.pCode = spv.data();
    VkShaderModule m = VK_NULL_HANDLE;
    SIMOPTICA_VK_CHECK(vk.vkCreateShaderModule(dev, &ci, nullptr, &m));
    return m;
  };

  auto spv_rgen = rt_->slang().compile_spirv({"pass_indirect_rt.slang", "rt_indirect_raygen", {}, shader_dir_});
  auto spv_miss = rt_->slang().compile_spirv({"pass_indirect_rt.slang", "rt_indirect_miss", {}, shader_dir_});
  auto spv_chit = rt_->slang().compile_spirv({"pass_indirect_rt.slang", "rt_indirect_chit", {}, shader_dir_});
  auto spv_ahit = rt_->slang().compile_spirv({"pass_indirect_rt.slang", "rt_indirect_ahit", {}, shader_dir_});

  VkShaderModule mod_rgen = VK_NULL_HANDLE;
  VkShaderModule mod_miss = VK_NULL_HANDLE;
  VkShaderModule mod_chit = VK_NULL_HANDLE;
  VkShaderModule mod_ahit = VK_NULL_HANDLE;
  try {
    mod_rgen = make_mod(spv_rgen);
    mod_miss = make_mod(spv_miss);
    mod_chit = make_mod(spv_chit);
    mod_ahit = make_mod(spv_ahit);

    VkPipelineShaderStageCreateInfo stages[4]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                 VK_SHADER_STAGE_RAYGEN_BIT_KHR, mod_rgen, "main", nullptr};
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                 VK_SHADER_STAGE_MISS_BIT_KHR, mod_miss, "main", nullptr};
    stages[2] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                 VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, mod_chit, "main", nullptr};
    stages[3] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                 VK_SHADER_STAGE_ANY_HIT_BIT_KHR, mod_ahit, "main", nullptr};

    VkRayTracingShaderGroupCreateInfoKHR groups[3]{};
    for (int i = 0; i < 3; ++i) {
      groups[i].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
      groups[i].generalShader = VK_SHADER_UNUSED_KHR;
      groups[i].closestHitShader = VK_SHADER_UNUSED_KHR;
      groups[i].anyHitShader = VK_SHADER_UNUSED_KHR;
      groups[i].intersectionShader = VK_SHADER_UNUSED_KHR;
    }
    groups[0].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
    groups[0].generalShader = 0;
    groups[1].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
    groups[1].generalShader = 1;
    groups[2].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
    groups[2].closestHitShader = 2;
    groups[2].anyHitShader = 3;

    VkRayTracingPipelineCreateInfoKHR rt_ci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
    rt_ci.stageCount = 4;
    rt_ci.pStages = stages;
    rt_ci.groupCount = 3;
    rt_ci.pGroups = groups;
    rt_ci.maxPipelineRayRecursionDepth = 1;
    rt_ci.layout = layout_;

    VkResult res = vk.vkCreateRayTracingPipelinesKHR(
        dev, VK_NULL_HANDLE, rt_->pipeline_cache(), 1, &rt_ci, nullptr, &pipe_rt_indirect_);
    vk.vkDestroyShaderModule(dev, mod_rgen, nullptr);
    vk.vkDestroyShaderModule(dev, mod_miss, nullptr);
    vk.vkDestroyShaderModule(dev, mod_chit, nullptr);
    vk.vkDestroyShaderModule(dev, mod_ahit, nullptr);
    mod_rgen = mod_miss = mod_chit = mod_ahit = VK_NULL_HANDLE;
    SIMOPTICA_VK_CHECK(res);

    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &rt_props;
    vkGetPhysicalDeviceProperties2(rt_->physical_device(), &props2);

    auto align_up = [](VkDeviceSize v, VkDeviceSize a) -> VkDeviceSize {
      return (a > 1) ? ((v + a - 1) & ~(a - 1)) : v;
    };
    const VkDeviceSize handle_size = rt_props.shaderGroupHandleSize;
    const VkDeviceSize handle_align = std::max<VkDeviceSize>(1, rt_props.shaderGroupHandleAlignment);
    const VkDeviceSize base_align = std::max<VkDeviceSize>(1, rt_props.shaderGroupBaseAlignment);
    const VkDeviceSize stride = align_up(handle_size, handle_align);
    const VkDeviceSize region_size = align_up(stride, base_align);

    std::vector<uint8_t> handles(3 * handle_size);
    SIMOPTICA_VK_CHECK(vk.vkGetRayTracingShaderGroupHandlesKHR(
        dev, pipe_rt_indirect_, 0, 3, handles.size(), handles.data()));

    sbt_buf_ = rhi::Buffer(
        *rt_, 3 * region_size,
        VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);

    auto* dst = static_cast<uint8_t*>(sbt_buf_.mapped());
    std::memset(dst, 0, static_cast<size_t>(3 * region_size));
    for (uint32_t i = 0; i < 3; ++i) {
      std::memcpy(dst + i * region_size, handles.data() + i * handle_size, static_cast<size_t>(handle_size));
    }
    sbt_buf_.flush(0, VK_WHOLE_SIZE);

    VkDeviceAddress base_addr = sbt_buf_.device_address();
    sbt_rgen_ = {base_addr + 0 * region_size, region_size, region_size};
    sbt_miss_ = {base_addr + 1 * region_size, stride, region_size};
    sbt_hit_ = {base_addr + 2 * region_size, stride, region_size};
    sbt_call_ = {0, 0, 0};
  } catch (...) {
    if (mod_rgen != VK_NULL_HANDLE) vk.vkDestroyShaderModule(dev, mod_rgen, nullptr);
    if (mod_miss != VK_NULL_HANDLE) vk.vkDestroyShaderModule(dev, mod_miss, nullptr);
    if (mod_chit != VK_NULL_HANDLE) vk.vkDestroyShaderModule(dev, mod_chit, nullptr);
    if (mod_ahit != VK_NULL_HANDLE) vk.vkDestroyShaderModule(dev, mod_ahit, nullptr);
    if (pipe_rt_indirect_ != VK_NULL_HANDLE) {
      vk.vkDestroyPipeline(dev, pipe_rt_indirect_, nullptr);
      pipe_rt_indirect_ = VK_NULL_HANDLE;
    }
    sbt_buf_.reset();
    throw;
  }
}

void PbrPipelineExecutor::record_pass_indirect_rt(
    VkCommandBuffer cmd, uint32_t view_slot, uint32_t width, uint32_t height) {
  ensure_rt_pipeline_ready();
  const auto& vk = rt_->vk();
  VkDescriptorSet sets[2] = {scene_ds_, view_ds_[view_slot]};
  vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe_rt_indirect_);
  vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout_, 0, 2, sets, 0, nullptr);
  vk.vkCmdTraceRaysKHR(cmd, &sbt_rgen_, &sbt_miss_, &sbt_hit_, &sbt_call_, width, height, 1u);
}

void PbrPipelineExecutor::record_pass_post(
    VkCommandBuffer cmd, uint32_t view_slot, uint32_t width, uint32_t height) {
  const auto& vk = rt_->vk();
  VkDescriptorSet sets[2] = {scene_ds_, view_ds_[view_slot]};
  // Round up pixel groups so non-multiple-of-4 pixel counts pack cleanly (Codex M1 #15)
  const uint32_t pixel_groups = (width * height + 3u) / 4u;
  vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_post_);
  vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 2, sets, 0, nullptr);
  vk.vkCmdDispatch(cmd, (pixel_groups + 255u) / 256u, 1u, 1u);
}

}  // namespace simoptica::pipeline
