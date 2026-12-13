// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#include "simoptica/rhi/buffer.hpp"

#include <utility>

#include "simoptica/rhi/backend_runtime.hpp"
#include "simoptica/rhi/vk_check.hpp"

namespace simoptica::rhi {

Buffer::Buffer(BackendRuntime& rt,
               VkDeviceSize size,
               VkBufferUsageFlags usage,
               VmaMemoryUsage memory_usage,
               VmaAllocationCreateFlags alloc_flags)
    : rt_(&rt), size_(size) {
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = size;
  bci.usage = usage;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VmaAllocationCreateInfo aci{};
  aci.usage = memory_usage;
  aci.flags = alloc_flags;

  VmaAllocationInfo alloc_info{};
  SIMOPTICA_VK_CHECK(vmaCreateBuffer(rt_->allocator(), &bci, &aci, &buffer_, &allocation_, &alloc_info));
  mapped_ = alloc_info.pMappedData;

  if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) {
    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bdai.buffer = buffer_;
    device_address_ = rt_->vk().vkGetBufferDeviceAddress(rt_->device(), &bdai);
  }
}

Buffer::~Buffer() { reset(); }

Buffer::Buffer(Buffer&& other) noexcept
    : rt_(std::exchange(other.rt_, nullptr)),
      buffer_(std::exchange(other.buffer_, VK_NULL_HANDLE)),
      allocation_(std::exchange(other.allocation_, VK_NULL_HANDLE)),
      size_(std::exchange(other.size_, 0)),
      device_address_(std::exchange(other.device_address_, 0)),
      mapped_(std::exchange(other.mapped_, nullptr)) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
  if (this != &other) {
    reset();
    rt_ = std::exchange(other.rt_, nullptr);
    buffer_ = std::exchange(other.buffer_, VK_NULL_HANDLE);
    allocation_ = std::exchange(other.allocation_, VK_NULL_HANDLE);
    size_ = std::exchange(other.size_, 0);
    device_address_ = std::exchange(other.device_address_, 0);
    mapped_ = std::exchange(other.mapped_, nullptr);
  }
  return *this;
}

void Buffer::reset() {
  if (rt_ && buffer_ != VK_NULL_HANDLE) {
    vmaDestroyBuffer(rt_->allocator(), buffer_, allocation_);
  }
  rt_ = nullptr;
  buffer_ = VK_NULL_HANDLE;
  allocation_ = VK_NULL_HANDLE;
  size_ = 0;
  device_address_ = 0;
  mapped_ = nullptr;
}

void Buffer::invalidate(VkDeviceSize offset, VkDeviceSize sz) const {
  if (rt_ && allocation_) {
    SIMOPTICA_VK_CHECK(vmaInvalidateAllocation(rt_->allocator(), allocation_, offset, sz));
  }
}

void Buffer::flush(VkDeviceSize offset, VkDeviceSize sz) const {
  if (rt_ && allocation_) {
    SIMOPTICA_VK_CHECK(vmaFlushAllocation(rt_->allocator(), allocation_, offset, sz));
  }
}

}  // namespace simoptica::rhi
