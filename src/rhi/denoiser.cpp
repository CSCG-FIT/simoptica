// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#include "simoptica/rhi/denoiser.hpp"

#include <stdexcept>
#include <string>

#include "simoptica/rhi/backend_runtime.hpp"

#if SIMOPTICA_ENABLE_DLSS
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>
#endif

namespace simoptica::rhi {

namespace {

void transition_img(VkCommandBuffer cmd,
                    Image2D* img,
                    VkImageLayout* staged,
                    VkImageLayout new_layout,
                    VkPipelineStageFlags2 src_stage,
                    VkAccessFlags2 src_access,
                    VkPipelineStageFlags2 dst_stage,
                    VkAccessFlags2 dst_access) {
  if (!img) return;
  if (staged) {
    img->transition_staged(cmd, *staged, new_layout, src_stage, src_access, dst_stage, dst_access);
  } else {
    img->transition(cmd, new_layout, src_stage, src_access, dst_stage, dst_access);
  }
}

}  // namespace

void PassthroughDenoiser::evaluate(VkCommandBuffer cmd, DenoiserInputs& inputs) {
  if (!inputs.color_hdr || !inputs.output_hdr) {
    throw std::invalid_argument("PassthroughDenoiser: color_hdr and output_hdr must be non-null.");
  }
  transition_img(cmd, inputs.color_hdr, inputs.color_layout,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
  transition_img(cmd, inputs.output_hdr, inputs.output_layout,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

  VkImageCopy2 region{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
  region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.extent = {inputs.width, inputs.height, 1};

  VkCopyImageInfo2 copy_info{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
  copy_info.srcImage = inputs.color_hdr->handle();
  copy_info.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  copy_info.dstImage = inputs.output_hdr->handle();
  copy_info.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  copy_info.regionCount = 1;
  copy_info.pRegions = &region;
  rt_.vk().vkCmdCopyImage2(cmd, &copy_info);

  transition_img(cmd, inputs.output_hdr, inputs.output_layout,
                 VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
}

struct DlssRrDenoiser::Impl {
#if SIMOPTICA_ENABLE_DLSS
  NVSDK_NGX_Handle* handle = nullptr;
  NVSDK_NGX_Parameter* params = nullptr;
#endif
  uint32_t width = 0;
  uint32_t height = 0;
  bool use_hw_depth = false;
};

#if SIMOPTICA_ENABLE_DLSS
namespace {

NVSDK_NGX_Resource_VK make_ngx_image(const Image2D& img, bool read_write) {
  NVSDK_NGX_Resource_VK res{};
  res.Type = NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW;
  res.ReadWrite = read_write;
  res.Resource.ImageViewInfo.ImageView = img.view();
  res.Resource.ImageViewInfo.Image = img.handle();
  res.Resource.ImageViewInfo.SubresourceRange = img.subresource_range();
  res.Resource.ImageViewInfo.Format = img.format();
  res.Resource.ImageViewInfo.Width = img.width();
  res.Resource.ImageViewInfo.Height = img.height();
  return res;
}

}  // namespace
#endif

DlssRrDenoiser::DlssRrDenoiser(BackendRuntime& rt) : rt_(rt), impl_(std::make_unique<Impl>()) {}

DlssRrDenoiser::~DlssRrDenoiser() noexcept { release(); }

bool DlssRrDenoiser::is_active() const {
#if SIMOPTICA_ENABLE_DLSS
  return rt_.has_dlss_rr() && impl_ && impl_->handle != nullptr;
#else
  return false;
#endif
}

void DlssRrDenoiser::release() noexcept {
#if SIMOPTICA_ENABLE_DLSS
  if (!impl_) return;
  try {
    std::lock_guard<std::mutex> lock(BackendRuntime::global_ngx_mutex());
    if (impl_->handle) {
      NVSDK_NGX_VULKAN_ReleaseFeature(impl_->handle);
      impl_->handle = nullptr;
    }
    if (impl_->params) {
      NVSDK_NGX_VULKAN_DestroyParameters(impl_->params);
      impl_->params = nullptr;
    }
  } catch (...) {
  }
  impl_->width = 0;
  impl_->height = 0;
#endif
}

void DlssRrDenoiser::ensure_size(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool use_hw_depth) {
#if SIMOPTICA_ENABLE_DLSS
  if (!rt_.has_dlss_rr()) {
    throw std::runtime_error("DlssRrDenoiser: DLSS-RR is not available on this device (" +
                             rt_.ngx_init_error() + ").");
  }
  if (impl_->handle && impl_->width == width && impl_->height == height &&
      impl_->use_hw_depth == use_hw_depth) {
    return;
  }

  release();

  std::lock_guard<std::mutex> lock(BackendRuntime::global_ngx_mutex());
  NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_AllocateParameters(&impl_->params);
  if (NVSDK_NGX_FAILED(r) || !impl_->params) {
    throw std::runtime_error("DlssRrDenoiser: NVSDK_NGX_VULKAN_AllocateParameters failed.");
  }

  impl_->params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA,
                     NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D);

  NVSDK_NGX_DLSSD_Create_Params create_params{};
  create_params.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
  create_params.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
  create_params.InUseHWDepth =
      use_hw_depth ? NVSDK_NGX_DLSS_Depth_Type_HW : NVSDK_NGX_DLSS_Depth_Type_Linear;
  create_params.InWidth = width;
  create_params.InHeight = height;
  create_params.InTargetWidth = width;
  create_params.InTargetHeight = height;
  create_params.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value_DLAA;
  create_params.InFeatureCreateFlags =
      NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
  create_params.InEnableOutputSubrects = false;

  r = NGX_VULKAN_CREATE_DLSSD_EXT1(
      rt_.device(), cmd, 1, 1, &impl_->handle, impl_->params, &create_params);
  if (NVSDK_NGX_FAILED(r) || !impl_->handle) {
    NVSDK_NGX_VULKAN_DestroyParameters(impl_->params);
    impl_->params = nullptr;
    throw std::runtime_error("DlssRrDenoiser: NGX_VULKAN_CREATE_DLSSD_EXT1 failed (code=" +
                             std::to_string(static_cast<unsigned>(r)) + ").");
  }

  impl_->width = width;
  impl_->height = height;
  impl_->use_hw_depth = use_hw_depth;
#else
  (void)cmd;
  (void)width;
  (void)height;
  (void)use_hw_depth;
  throw std::runtime_error("SimOptica was built with -DENABLE_DLSS=OFF.");
#endif
}

void DlssRrDenoiser::evaluate(VkCommandBuffer cmd, DenoiserInputs& inputs) {
#if SIMOPTICA_ENABLE_DLSS
  ensure_size(cmd, inputs.width, inputs.height, inputs.use_hw_depth);

  auto to_read = [&](Image2D* img, VkImageLayout* staged) {
    transition_img(cmd, img, staged,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
  };
  to_read(inputs.color_hdr, inputs.color_layout);
  to_read(inputs.diffuse_albedo, inputs.diffuse_layout);
  to_read(inputs.specular_albedo, inputs.specular_layout);
  to_read(inputs.normal_roughness, inputs.normal_rough_layout);
  to_read(inputs.depth, inputs.depth_layout);
  to_read(inputs.motion_vectors, inputs.motion_layout);
  to_read(inputs.specular_hit_dist, inputs.spec_hit_layout);

  transition_img(cmd, inputs.output_hdr, inputs.output_layout,
                 VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_SHADER_WRITE_BIT);

  NVSDK_NGX_Resource_VK res_color = make_ngx_image(*inputs.color_hdr, false);
  NVSDK_NGX_Resource_VK res_output = make_ngx_image(*inputs.output_hdr, true);
  NVSDK_NGX_Resource_VK res_diff_alb = make_ngx_image(*inputs.diffuse_albedo, false);
  NVSDK_NGX_Resource_VK res_spec_alb = make_ngx_image(*inputs.specular_albedo, false);
  NVSDK_NGX_Resource_VK res_norm_rough = make_ngx_image(*inputs.normal_roughness, false);
  NVSDK_NGX_Resource_VK res_depth = make_ngx_image(*inputs.depth, false);
  NVSDK_NGX_Resource_VK res_mvec = make_ngx_image(*inputs.motion_vectors, false);
  NVSDK_NGX_Resource_VK res_spec_hit{};

  NVSDK_NGX_VK_DLSSD_Eval_Params eval{};
  eval.pInColor = &res_color;
  eval.pInOutput = &res_output;
  eval.pInDiffuseAlbedo = &res_diff_alb;
  eval.pInSpecularAlbedo = &res_spec_alb;
  eval.pInNormals = &res_norm_rough;
  eval.pInRoughness = &res_norm_rough;
  eval.pInDepth = &res_depth;
  eval.pInMotionVectors = &res_mvec;
  if (inputs.specular_hit_dist) {
    res_spec_hit = make_ngx_image(*inputs.specular_hit_dist, false);
    eval.pInSpecularHitDistance = &res_spec_hit;
  }

  eval.InJitterOffsetX = inputs.jitter_x;
  eval.InJitterOffsetY = inputs.jitter_y;
  eval.InRenderSubrectDimensions = {inputs.width, inputs.height};
  eval.InReset = inputs.reset_history ? 1 : 0;
  eval.InMVScaleX = 1.0f;
  eval.InMVScaleY = 1.0f;
  eval.InPreExposure = 1.0f;
  eval.InExposureScale = 1.0f;
  eval.InToneMapperType = NVSDK_NGX_TONEMAPPER_STRING;
  eval.pInWorldToViewMatrix = inputs.world_to_view.data();
  eval.pInViewToClipMatrix = inputs.view_to_clip.data();

  {
    std::lock_guard<std::mutex> lock(BackendRuntime::global_ngx_mutex());
    NVSDK_NGX_Result r = NGX_VULKAN_EVALUATE_DLSSD_EXT(cmd, impl_->handle, impl_->params, &eval);
    if (NVSDK_NGX_FAILED(r)) {
      throw std::runtime_error("DlssRrDenoiser: NGX_VULKAN_EVALUATE_DLSSD_EXT failed (code=" +
                               std::to_string(static_cast<unsigned>(r)) + ").");
    }
  }

  transition_img(cmd, inputs.output_hdr, inputs.output_layout,
                 VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
#else
  (void)cmd;
  (void)inputs;
  throw std::runtime_error("SimOptica was built with -DENABLE_DLSS=OFF.");
#endif
}

}  // namespace simoptica::rhi
