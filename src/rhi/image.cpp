// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#include "simoptica/rhi/image.hpp"

#include <utility>

#include "simoptica/rhi/backend_runtime.hpp"
#include "simoptica/rhi/vk_check.hpp"

namespace simoptica::rhi {

Image2D::Image2D(BackendRuntime& rt,
                 uint32_t width,
                 uint32_t height,
                 VkFormat format,
                 VkImageUsageFlags usage,
                 VkImageAspectFlags aspect,
                 uint32_t mip_levels)
    : rt_(&rt),
      format_(format),
      aspect_(aspect),
      width_(width),
      height_(height),
      mip_levels_(mip_levels > 0 ? mip_levels : 1u) {
  try {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1};
    ici.mipLevels = mip_levels_;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    SIMOPTICA_VK_CHECK(vmaCreateImage(rt_->allocator(), &ici, &aci, &image_, &allocation_, nullptr));

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = image_;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = format;
    ivci.subresourceRange = subresource_range();
    SIMOPTICA_VK_CHECK(rt_->vk().vkCreateImageView(rt_->device(), &ivci, nullptr, &view_));
  } catch (...) {
    reset();
    throw;
  }
}

Image2D::~Image2D() noexcept { reset(); }

Image2D::Image2D(Image2D&& other) noexcept
    : rt_(std::exchange(other.rt_, nullptr)),
      image_(std::exchange(other.image_, VK_NULL_HANDLE)),
      allocation_(std::exchange(other.allocation_, VK_NULL_HANDLE)),
      view_(std::exchange(other.view_, VK_NULL_HANDLE)),
      format_(std::exchange(other.format_, VK_FORMAT_UNDEFINED)),
      aspect_(std::exchange(other.aspect_, VK_IMAGE_ASPECT_COLOR_BIT)),
      width_(std::exchange(other.width_, 0)),
      height_(std::exchange(other.height_, 0)),
      mip_levels_(std::exchange(other.mip_levels_, 1u)),
      layout_(std::exchange(other.layout_, VK_IMAGE_LAYOUT_UNDEFINED)) {}

Image2D& Image2D::operator=(Image2D&& other) noexcept {
  if (this != &other) {
    reset();
    rt_ = std::exchange(other.rt_, nullptr);
    image_ = std::exchange(other.image_, VK_NULL_HANDLE);
    allocation_ = std::exchange(other.allocation_, VK_NULL_HANDLE);
    view_ = std::exchange(other.view_, VK_NULL_HANDLE);
    format_ = std::exchange(other.format_, VK_FORMAT_UNDEFINED);
    aspect_ = std::exchange(other.aspect_, VK_IMAGE_ASPECT_COLOR_BIT);
    width_ = std::exchange(other.width_, 0);
    height_ = std::exchange(other.height_, 0);
    mip_levels_ = std::exchange(other.mip_levels_, 1u);
    layout_ = std::exchange(other.layout_, VK_IMAGE_LAYOUT_UNDEFINED);
  }
  return *this;
}

void Image2D::reset() noexcept {
  if (rt_) {
    if (view_ != VK_NULL_HANDLE) {
      rt_->vk().vkDestroyImageView(rt_->device(), view_, nullptr);
    }
    if (image_ != VK_NULL_HANDLE) {
      vmaDestroyImage(rt_->allocator(), image_, allocation_);
    }
  }
  rt_ = nullptr;
  image_ = VK_NULL_HANDLE;
  allocation_ = VK_NULL_HANDLE;
  view_ = VK_NULL_HANDLE;
  format_ = VK_FORMAT_UNDEFINED;
  width_ = 0;
  height_ = 0;
  mip_levels_ = 1u;
  layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
}

void Image2D::transition_staged(VkCommandBuffer cmd,
                                VkImageLayout& tracked_layout,
                                VkImageLayout new_layout,
                                VkPipelineStageFlags2 src_stage,
                                VkAccessFlags2 src_access,
                                VkPipelineStageFlags2 dst_stage,
                                VkAccessFlags2 dst_access) const {
  VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
  barrier.srcStageMask = src_stage;
  barrier.srcAccessMask = src_access;
  barrier.dstStageMask = dst_stage;
  barrier.dstAccessMask = dst_access;
  barrier.oldLayout = tracked_layout;
  barrier.newLayout = new_layout;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = image_;
  barrier.subresourceRange = subresource_range();

  VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dep.imageMemoryBarrierCount = 1;
  dep.pImageMemoryBarriers = &barrier;
  rt_->vk().vkCmdPipelineBarrier2(cmd, &dep);

  tracked_layout = new_layout;
}

void Image2D::transition(VkCommandBuffer cmd,
                         VkImageLayout new_layout,
                         VkPipelineStageFlags2 src_stage,
                         VkAccessFlags2 src_access,
                         VkPipelineStageFlags2 dst_stage,
                         VkAccessFlags2 dst_access) {
  transition_staged(cmd, layout_, new_layout, src_stage, src_access, dst_stage, dst_access);
}

}  // namespace simoptica::rhi
