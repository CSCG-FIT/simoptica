// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#include "simoptica/rhi/cuda_interop.hpp"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "simoptica/rhi/backend_runtime.hpp"
#include "simoptica/rhi/vk_check.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#if SIMOPTICA_ENABLE_CUDA_INTEROP
#include <cuda_runtime_api.h>
#endif

namespace simoptica::rhi {

namespace {

#if SIMOPTICA_ENABLE_CUDA_INTEROP
void cuda_check(cudaError_t err, const char* expr) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error in ") + expr + ": " + cudaGetErrorString(err));
  }
}

// Restores caller's active CUDA device upon scope exit (Codex #23).
class ScopedCudaDevice {
 public:
  explicit ScopedCudaDevice(int32_t target_dev, bool throwing = true) {
    if (target_dev < 0) return;
    int prev = -1;
    if (cudaGetDevice(&prev) == cudaSuccess) {
      prev_dev_ = prev;
    }
    if (prev_dev_ != target_dev) {
      cudaError_t err = cudaSetDevice(target_dev);
      if (err != cudaSuccess) {
        if (throwing) {
          cuda_check(err, "cudaSetDevice");
        } else {
          std::cerr << "[SimOptica][CUDA] cudaSetDevice(" << target_dev
                    << ") failed during cleanup: " << cudaGetErrorString(err) << "\n";
        }
        return;
      }
      changed_ = true;
    }
  }
  ~ScopedCudaDevice() noexcept {
    if (changed_ && prev_dev_ >= 0) {
      cudaSetDevice(prev_dev_);
    }
  }
  ScopedCudaDevice(const ScopedCudaDevice&) = delete;
  ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;

 private:
  int prev_dev_ = -1;
  bool changed_ = false;
};

uint32_t find_memory_type(VkPhysicalDevice pd, uint32_t type_filter, VkMemoryPropertyFlags props) {
  VkPhysicalDeviceMemoryProperties mem_props{};
  vkGetPhysicalDeviceMemoryProperties(pd, &mem_props);
  for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
    if ((type_filter & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & props) == props) {
      return i;
    }
  }
  throw std::runtime_error("CudaExportBuffer: failed to find suitable Vulkan device-local memory type.");
}
#endif

}  // namespace

int32_t find_cuda_device_by_uuid(const uint8_t vk_uuid[VK_UUID_SIZE]) {
#if SIMOPTICA_ENABLE_CUDA_INTEROP
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
      if (std::memcmp(prop.uuid.bytes, vk_uuid, VK_UUID_SIZE) == 0) {
        return i;
      }
    }
  }
  return -1;
#else
  (void)vk_uuid;
  return -1;
#endif
}

bool get_cuda_device_uuid(int32_t cuda_device, uint8_t out_uuid[VK_UUID_SIZE]) {
#if SIMOPTICA_ENABLE_CUDA_INTEROP
  if (cuda_device < 0) return false;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || cuda_device >= count) return false;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, cuda_device) != cudaSuccess) return false;
  std::memcpy(out_uuid, prop.uuid.bytes, VK_UUID_SIZE);
  return true;
#else
  (void)cuda_device;
  (void)out_uuid;
  return false;
#endif
}

// ---------------------------------------------------------------------------
// CudaExportBuffer
// ---------------------------------------------------------------------------
CudaExportBuffer::CudaExportBuffer(
    std::shared_ptr<BackendRuntime> rt, VkDeviceSize size, VkBufferUsageFlags usage)
    : rt_(std::move(rt)), size_(size) {
#if SIMOPTICA_ENABLE_CUDA_INTEROP
  if (!rt_ || !rt_->has_cuda_interop() || rt_->cuda_device_index() < 0) {
    throw std::runtime_error("CudaExportBuffer: CUDA interop is not available on this BackendRuntime.");
  }
  cuda_device_index_ = rt_->cuda_device_index();

  try {
    ScopedCudaDevice dev_guard(cuda_device_index_);

    VkExternalMemoryBufferCreateInfo ext_buf_ci{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
#ifdef _WIN32
    ext_buf_ci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
    ext_buf_ci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.pNext = &ext_buf_ci;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    SIMOPTICA_VK_CHECK(rt_->vk().vkCreateBuffer(rt_->device(), &bci, nullptr, &buffer_));

    VkMemoryRequirements mem_req{};
    rt_->vk().vkGetBufferMemoryRequirements(rt_->device(), buffer_, &mem_req);

    VkMemoryDedicatedAllocateInfo ded_ai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    ded_ai.buffer = buffer_;

    VkExportMemoryAllocateInfo exp_ai{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    exp_ai.pNext = &ded_ai;
    exp_ai.handleTypes = ext_buf_ci.handleTypes;

    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &exp_ai;
    ai.allocationSize = mem_req.size;
    ai.memoryTypeIndex = find_memory_type(
        rt_->physical_device(), mem_req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    SIMOPTICA_VK_CHECK(rt_->vk().vkAllocateMemory(rt_->device(), &ai, nullptr, &memory_));
    SIMOPTICA_VK_CHECK(rt_->vk().vkBindBufferMemory(rt_->device(), buffer_, memory_, 0));

    cudaExternalMemoryHandleDesc desc{};
    desc.size = mem_req.size;
    // Required by CUDA when importing a Vulkan dedicated allocation (Codex #4)
    desc.flags = cudaExternalMemoryDedicated;
#ifdef _WIN32
    VkMemoryGetWin32HandleInfoKHR hinfo{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
    hinfo.memory = memory_;
    hinfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    HANDLE h = nullptr;
    SIMOPTICA_VK_CHECK(rt_->vk().vkGetMemoryWin32HandleKHR(rt_->device(), &hinfo, &h));
    win32_handle_ = h;
    desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    desc.handle.win32.handle = h;
#else
    VkMemoryGetFdInfoKHR finfo{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    finfo.memory = memory_;
    finfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    int fd = -1;
    SIMOPTICA_VK_CHECK(rt_->vk().vkGetMemoryFdKHR(rt_->device(), &finfo, &fd));
    posix_fd_ = fd;
    desc.type = cudaExternalMemoryHandleTypeOpaqueFd;
    desc.handle.fd = fd;
#endif

    cudaExternalMemory_t ext_mem = nullptr;
    cuda_check(cudaImportExternalMemory(&ext_mem, &desc), "cudaImportExternalMemory");
#ifndef _WIN32
    posix_fd_ = -1;  // CUDA assumes ownership of POSIX FD on success
#endif
    cuda_ext_mem_ = ext_mem;

    cudaExternalMemoryBufferDesc buf_desc{};
    buf_desc.offset = 0;
    buf_desc.size = size;
    buf_desc.flags = 0;
    cuda_check(cudaExternalMemoryGetMappedBuffer(&cuda_ptr_, ext_mem, &buf_desc),
               "cudaExternalMemoryGetMappedBuffer");
  } catch (...) {
    reset();
    throw;
  }
#else
  (void)usage;
  throw std::runtime_error("SimOptica was built with -DENABLE_CUDA_INTEROP=OFF.");
#endif
}

CudaExportBuffer::~CudaExportBuffer() noexcept { reset(); }

void CudaExportBuffer::record_consumer_stream(void* cuda_stream) {
#if SIMOPTICA_ENABLE_CUDA_INTEROP
  std::lock_guard<std::mutex> lock(consumer_mutex_);
  if (cuda_device_index_ < 0 || !cuda_ptr_) return;
  ScopedCudaDevice dev_guard(cuda_device_index_);
  cudaEvent_t ev = nullptr;
  cuda_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreateWithFlags");
  cudaError_t r = cudaEventRecord(ev, static_cast<cudaStream_t>(cuda_stream));
  if (r != cudaSuccess) {
    cudaEventDestroy(ev);
    cuda_check(r, "cudaEventRecord");
  }
  pending_events_.push_back(ev);
#else
  (void)cuda_stream;
#endif
}

void CudaExportBuffer::record_consumer_stream_noexcept(void* cuda_stream) noexcept {
#if SIMOPTICA_ENABLE_CUDA_INTEROP
  try {
    std::lock_guard<std::mutex> lock(consumer_mutex_);
    if (cuda_device_index_ < 0 || !cuda_ptr_) return;
    ScopedCudaDevice dev_guard(cuda_device_index_, /*throwing=*/false);
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) return;
    if (cudaEventRecord(ev, static_cast<cudaStream_t>(cuda_stream)) != cudaSuccess) {
      cudaEventDestroy(ev);
      return;
    }
    pending_events_.push_back(ev);
  } catch (...) {
  }
#else
  (void)cuda_stream;
#endif
}

void CudaExportBuffer::wait_consumer_complete() const {
#if SIMOPTICA_ENABLE_CUDA_INTEROP
  std::lock_guard<std::mutex> lock(consumer_mutex_);
  if (pending_events_.empty() || cuda_device_index_ < 0) return;
  ScopedCudaDevice dev_guard(cuda_device_index_);
  std::vector<void*> events;
  events.swap(pending_events_);
  cudaError_t first_err = cudaSuccess;
  for (void* raw : events) {
    auto ev = static_cast<cudaEvent_t>(raw);
    cudaError_t err = cudaEventSynchronize(ev);
    if (err != cudaSuccess && first_err == cudaSuccess) first_err = err;
    cudaEventDestroy(ev);
  }
  if (first_err != cudaSuccess) {
    cuda_check(first_err, "cudaEventSynchronize");
  }
#endif
}

void CudaExportBuffer::reset() noexcept {
#if SIMOPTICA_ENABLE_CUDA_INTEROP
  if (cuda_device_index_ >= 0) {
    ScopedCudaDevice dev_guard(cuda_device_index_, /*throwing=*/false);
    {
      std::lock_guard<std::mutex> lock(consumer_mutex_);
      for (void* raw : pending_events_) {
        auto ev = static_cast<cudaEvent_t>(raw);
        cudaError_t err = cudaEventSynchronize(ev);
        if (err != cudaSuccess) {
          std::cerr << "[SimOptica][CUDA] consumer event sync failed during cleanup: "
                    << cudaGetErrorString(err) << "\n";
        }
        cudaEventDestroy(ev);
      }
      pending_events_.clear();
    }
    if (cuda_ptr_) {
      cudaFree(cuda_ptr_);
      cuda_ptr_ = nullptr;
    }
    if (cuda_ext_mem_) {
      cudaDestroyExternalMemory(static_cast<cudaExternalMemory_t>(cuda_ext_mem_));
      cuda_ext_mem_ = nullptr;
    }
  }
#endif
#ifdef _WIN32
  if (win32_handle_) {
    CloseHandle(static_cast<HANDLE>(win32_handle_));
    win32_handle_ = nullptr;
  }
#else
  if (posix_fd_ >= 0) {
    close(posix_fd_);
    posix_fd_ = -1;
  }
#endif
  if (rt_) {
    if (buffer_ != VK_NULL_HANDLE) {
      rt_->vk().vkDestroyBuffer(rt_->device(), buffer_, nullptr);
    }
    if (memory_ != VK_NULL_HANDLE) {
      rt_->vk().vkFreeMemory(rt_->device(), memory_, nullptr);
    }
  }
  rt_.reset();
  buffer_ = VK_NULL_HANDLE;
  memory_ = VK_NULL_HANDLE;
  size_ = 0;
  cuda_device_index_ = -1;
  released_to_external_ = false;
}

// ---------------------------------------------------------------------------
// CudaExternalTimelineSemaphore
// ---------------------------------------------------------------------------
CudaExternalTimelineSemaphore::CudaExternalTimelineSemaphore(
    std::shared_ptr<BackendRuntime> rt, VkSemaphore vk_timeline_semaphore)
    : rt_(std::move(rt)) {
#if SIMOPTICA_ENABLE_CUDA_INTEROP
  if (!rt_ || !rt_->has_cuda_interop() || rt_->cuda_device_index() < 0) {
    throw std::runtime_error("CudaExternalTimelineSemaphore: CUDA interop unavailable.");
  }
  cuda_device_index_ = rt_->cuda_device_index();

  try {
    ScopedCudaDevice dev_guard(cuda_device_index_);

    cudaExternalSemaphoreHandleDesc desc{};
#ifdef _WIN32
    VkSemaphoreGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
    info.semaphore = vk_timeline_semaphore;
    info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    HANDLE h = nullptr;
    SIMOPTICA_VK_CHECK(rt_->vk().vkGetSemaphoreWin32HandleKHR(rt_->device(), &info, &h));
    win32_handle_ = h;
    desc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    desc.handle.win32.handle = h;
#else
    VkSemaphoreGetFdInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    info.semaphore = vk_timeline_semaphore;
    info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    int fd = -1;
    SIMOPTICA_VK_CHECK(rt_->vk().vkGetSemaphoreFdKHR(rt_->device(), &info, &fd));
    posix_fd_ = fd;
    desc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
    desc.handle.fd = fd;
#endif

    cudaExternalSemaphore_t ext_sem = nullptr;
    cuda_check(cudaImportExternalSemaphore(&ext_sem, &desc), "cudaImportExternalSemaphore");
#ifndef _WIN32
    posix_fd_ = -1;
#endif
    cuda_ext_sem_ = ext_sem;

    cudaEvent_t ev = nullptr;
    cuda_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreateWithFlags");
    last_wait_event_ = ev;
  } catch (...) {
    reset();
    throw;
  }
#else
  (void)vk_timeline_semaphore;
  throw std::runtime_error("SimOptica was built with -DENABLE_CUDA_INTEROP=OFF.");
#endif
}

CudaExternalTimelineSemaphore::~CudaExternalTimelineSemaphore() noexcept { reset(); }

void CudaExternalTimelineSemaphore::wait_on_stream(uint64_t timeline_value, void* cuda_stream) {
#if SIMOPTICA_ENABLE_CUDA_INTEROP
  std::lock_guard<std::mutex> lock(wait_mutex_);
  if (!cuda_ext_sem_ || timeline_value == 0) return;
  ScopedCudaDevice dev_guard(cuda_device_index_);
  cudaExternalSemaphoreWaitParams params{};
  params.params.fence.value = timeline_value;
  auto sem = static_cast<cudaExternalSemaphore_t>(cuda_ext_sem_);
  auto stream = static_cast<cudaStream_t>(cuda_stream);
  cuda_check(cudaWaitExternalSemaphoresAsync(&sem, &params, 1, stream),
             "cudaWaitExternalSemaphoresAsync");
  if (last_wait_event_) {
    cuda_check(cudaEventRecord(static_cast<cudaEvent_t>(last_wait_event_), stream), "cudaEventRecord");
    has_pending_wait_ = true;
  }
#else
  (void)timeline_value;
  (void)cuda_stream;
#endif
}

void CudaExternalTimelineSemaphore::drain_waits() noexcept {
#if SIMOPTICA_ENABLE_CUDA_INTEROP
  try {
    std::lock_guard<std::mutex> lock(wait_mutex_);
    if (!last_wait_event_ || !has_pending_wait_) return;
    ScopedCudaDevice dev_guard(cuda_device_index_, /*throwing=*/false);
    cudaError_t err = cudaEventSynchronize(static_cast<cudaEvent_t>(last_wait_event_));
    if (err != cudaSuccess) {
      std::cerr << "[SimOptica][CUDA] external semaphore drain failed: " << cudaGetErrorString(err) << "\n";
    }
    has_pending_wait_ = false;
  } catch (...) {
  }
#endif
}

void CudaExternalTimelineSemaphore::reset() noexcept {
#if SIMOPTICA_ENABLE_CUDA_INTEROP
  drain_waits();
  if (cuda_device_index_ >= 0) {
    ScopedCudaDevice dev_guard(cuda_device_index_, /*throwing=*/false);
    if (last_wait_event_) {
      cudaEventDestroy(static_cast<cudaEvent_t>(last_wait_event_));
      last_wait_event_ = nullptr;
    }
    if (cuda_ext_sem_) {
      cudaDestroyExternalSemaphore(static_cast<cudaExternalSemaphore_t>(cuda_ext_sem_));
      cuda_ext_sem_ = nullptr;
    }
  }
#endif
#ifdef _WIN32
  if (win32_handle_) {
    CloseHandle(static_cast<HANDLE>(win32_handle_));
    win32_handle_ = nullptr;
  }
#else
  if (posix_fd_ >= 0) {
    close(posix_fd_);
    posix_fd_ = -1;
  }
#endif
  rt_.reset();
  cuda_device_index_ = -1;
}

}  // namespace simoptica::rhi
