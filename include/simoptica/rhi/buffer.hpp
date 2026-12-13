// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstddef>
#include <cstdint>

namespace simoptica::rhi {

class BackendRuntime;

class Buffer {
 public:
  Buffer() = default;
  Buffer(BackendRuntime& rt,
         VkDeviceSize size,
         VkBufferUsageFlags usage,
         VmaMemoryUsage memory_usage = VMA_MEMORY_USAGE_AUTO,
         VmaAllocationCreateFlags alloc_flags = 0);
  ~Buffer();

  Buffer(Buffer&& other) noexcept;
  Buffer& operator=(Buffer&& other) noexcept;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void reset();
  bool valid() const { return buffer_ != VK_NULL_HANDLE; }

  VkBuffer handle() const { return buffer_; }
  VkDeviceSize size() const { return size_; }
  VkDeviceAddress device_address() const { return device_address_; }
  void* mapped() const { return mapped_; }

  void invalidate(VkDeviceSize offset = 0, VkDeviceSize sz = VK_WHOLE_SIZE) const;
  void flush(VkDeviceSize offset = 0, VkDeviceSize sz = VK_WHOLE_SIZE) const;

 private:
  BackendRuntime* rt_ = nullptr;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VmaAllocation allocation_ = VK_NULL_HANDLE;
  VkDeviceSize size_ = 0;
  VkDeviceAddress device_address_ = 0;
  void* mapped_ = nullptr;
};

}  // namespace simoptica::rhi
