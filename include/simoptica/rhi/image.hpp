// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>

namespace simoptica::rhi {

class BackendRuntime;

class Image2D {
 public:
  Image2D() = default;
  Image2D(BackendRuntime& rt,
          uint32_t width,
          uint32_t height,
          VkFormat format,
          VkImageUsageFlags usage,
          VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
          uint32_t mip_levels = 1);
  ~Image2D() noexcept;

  Image2D(Image2D&& other) noexcept;
  Image2D& operator=(Image2D&& other) noexcept;
  Image2D(const Image2D&) = delete;
  Image2D& operator=(const Image2D&) = delete;

  void reset() noexcept;
  bool valid() const { return image_ != VK_NULL_HANDLE; }

  VkImage handle() const { return image_; }
  VkImageView view() const { return view_; }
  VkFormat format() const { return format_; }
  VkImageAspectFlags aspect() const { return aspect_; }
  uint32_t width() const { return width_; }
  uint32_t height() const { return height_; }
  uint32_t mip_levels() const { return mip_levels_; }
  VkImageLayout layout() const { return layout_; }
  void set_tracked_layout(VkImageLayout l) { layout_ = l; }

  VkImageSubresourceRange subresource_range() const {
    return VkImageSubresourceRange{aspect_, 0, mip_levels_, 0, 1};
  }

  // Emits a sync2 barrier using an external caller-staged layout variable (transactional recording).
  void transition_staged(VkCommandBuffer cmd,
                         VkImageLayout& tracked_layout,
                         VkImageLayout new_layout,
                         VkPipelineStageFlags2 src_stage,
                         VkAccessFlags2 src_access,
                         VkPipelineStageFlags2 dst_stage,
                         VkAccessFlags2 dst_access) const;

  void transition(VkCommandBuffer cmd,
                  VkImageLayout new_layout,
                  VkPipelineStageFlags2 src_stage,
                  VkAccessFlags2 src_access,
                  VkPipelineStageFlags2 dst_stage,
                  VkAccessFlags2 dst_access);

 private:
  BackendRuntime* rt_ = nullptr;
  VkImage image_ = VK_NULL_HANDLE;
  VmaAllocation allocation_ = VK_NULL_HANDLE;
  VkImageView view_ = VK_NULL_HANDLE;
  VkFormat format_ = VK_FORMAT_UNDEFINED;
  VkImageAspectFlags aspect_ = VK_IMAGE_ASPECT_COLOR_BIT;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  uint32_t mip_levels_ = 1;
  VkImageLayout layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
};

}  // namespace simoptica::rhi
