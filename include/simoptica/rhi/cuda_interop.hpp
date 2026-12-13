// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <volk.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace simoptica::rhi {

class BackendRuntime;

// Device-local Vulkan buffer backed by dedicated exportable memory and mapped into CUDA.
// Retains a shared_ptr to BackendRuntime so external DLPack tensors can safely outlive a Renderer.
class CudaExportBuffer {
 public:
  CudaExportBuffer() = default;
  CudaExportBuffer(std::shared_ptr<BackendRuntime> rt, VkDeviceSize size, VkBufferUsageFlags usage);
  ~CudaExportBuffer() noexcept;

  CudaExportBuffer(const CudaExportBuffer&) = delete;
  CudaExportBuffer& operator=(const CudaExportBuffer&) = delete;

  void reset() noexcept;
  bool valid() const { return buffer_ != VK_NULL_HANDLE; }

  VkBuffer vk_buffer() const { return buffer_; }
  VkDeviceSize size() const { return size_; }
  void* cuda_device_ptr() const { return cuda_ptr_; }
  int32_t cuda_device_index() const { return cuda_device_index_; }

  bool released_to_external() const { return released_to_external_; }
  void set_released_to_external(bool v) { released_to_external_ = v; }

  // Records a CUDA event on `cuda_stream` representing completion of external CUDA consumption.
  // Retains all outstanding consumer stream events so multi-stream consumers never clobber one another.
  void record_consumer_stream(void* cuda_stream);
  void record_consumer_stream_noexcept(void* cuda_stream) noexcept;
  // Blocks host until ALL recorded CUDA consumer stream work on this buffer has completed.
  void wait_consumer_complete() const;

 private:
  std::shared_ptr<BackendRuntime> rt_;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  VkDeviceSize size_ = 0;
  int32_t cuda_device_index_ = -1;
  void* cuda_ext_mem_ = nullptr;
  void* cuda_ptr_ = nullptr;
  mutable std::mutex consumer_mutex_;
  mutable std::vector<void*> pending_events_;  // cudaEvent_t per consumer stream
  bool released_to_external_ = false;
#ifdef _WIN32
  void* win32_handle_ = nullptr;
#else
  int posix_fd_ = -1;
#endif
};

// Imports a Vulkan external timeline semaphore into CUDA for GPU-side synchronization.
class CudaExternalTimelineSemaphore {
 public:
  CudaExternalTimelineSemaphore() = default;
  CudaExternalTimelineSemaphore(std::shared_ptr<BackendRuntime> rt, VkSemaphore vk_timeline_semaphore);
  ~CudaExternalTimelineSemaphore() noexcept;

  CudaExternalTimelineSemaphore(const CudaExternalTimelineSemaphore&) = delete;
  CudaExternalTimelineSemaphore& operator=(const CudaExternalTimelineSemaphore&) = delete;

  void reset() noexcept;
  bool valid() const { return cuda_ext_sem_ != nullptr; }

  // Enqueues a GPU-side wait on `cuda_stream` (0 = default stream) for `timeline_value`,
  // and records a completion event so teardown can safely drain outstanding CUDA waits.
  void wait_on_stream(uint64_t timeline_value, void* cuda_stream = nullptr);
  void drain_waits() noexcept;

 private:
  std::shared_ptr<BackendRuntime> rt_;
  int32_t cuda_device_index_ = -1;
  void* cuda_ext_sem_ = nullptr;
  mutable std::mutex wait_mutex_;
  void* last_wait_event_ = nullptr;  // cudaEvent_t
  bool has_pending_wait_ = false;
#ifdef _WIN32
  void* win32_handle_ = nullptr;
#else
  int posix_fd_ = -1;
#endif
};

int32_t find_cuda_device_by_uuid(const uint8_t vk_uuid[VK_UUID_SIZE]);
bool get_cuda_device_uuid(int32_t cuda_device, uint8_t out_uuid[VK_UUID_SIZE]);

}  // namespace simoptica::rhi
