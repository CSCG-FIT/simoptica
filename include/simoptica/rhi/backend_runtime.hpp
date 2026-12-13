// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "simoptica/types.hpp"

#if SIMOPTICA_ENABLE_DLSS
struct NVSDK_NGX_Parameter;
#endif

namespace simoptica::rhi {

class SlangCompiler;

struct RuntimeOptions {
  int32_t cuda_device = -1;
  bool enable_validation = false;
  std::string pipeline_cache_dir;
  std::string ngx_data_dir;
};

// Process-level long-lived GPU runtime keyed canonically by resolved physical GPU UUID.
// Uses per-device VolkDeviceTable dispatch (never overwrites global device pointers across GPUs)
// and a process-wide NGX mutex per the NGX SDK non-thread-safety contract.
class BackendRuntime {
 public:
  static std::shared_ptr<BackendRuntime> acquire(const RuntimeOptions& opts);
  static void shutdown_all() noexcept;
  static std::mutex& global_ngx_mutex();
  static std::string resolve_default_shader_dir();

  ~BackendRuntime() noexcept;
  BackendRuntime(const BackendRuntime&) = delete;
  BackendRuntime& operator=(const BackendRuntime&) = delete;

  VkInstance instance() const { return instance_; }
  VkPhysicalDevice physical_device() const { return physical_device_; }
  VkDevice device() const { return device_; }
  const VolkDeviceTable& vk() const { return vk_; }
  VkQueue queue() const { return queue_; }
  uint32_t queue_family() const { return queue_family_; }
  VmaAllocator allocator() const { return allocator_; }
  VkPipelineCache pipeline_cache() const { return pipeline_cache_; }
  SlangCompiler& slang() { return *slang_; }
  const VkPhysicalDeviceLimits& limits() const { return limits_; }

  std::mutex& queue_mutex() { return queue_mutex_; }

  bool has_ray_query() const { return has_ray_query_; }
  bool has_ray_tracing_pipeline() const { return has_ray_tracing_pipeline_; }
  bool has_cuda_interop() const { return has_cuda_interop_; }
  bool has_dlss_rr() const { return has_dlss_rr_; }
  bool has_sampler_anisotropy() const { return has_sampler_anisotropy_; }
  bool validation_enabled() const { return validation_enabled_; }
  bool sync_validation_enabled() const { return sync_validation_enabled_; }
  int32_t cuda_device_index() const { return cuda_device_index_; }
  const std::array<uint8_t, VK_UUID_SIZE>& gpu_uuid() const { return gpu_uuid_; }

  uint64_t validation_error_count() const;
  void reset_validation_error_count();
  std::string last_validation_message() const;

  DeviceInfo device_info() const;

  void wait_idle();
  void wait_idle_noexcept() noexcept;

#if SIMOPTICA_ENABLE_DLSS
  NVSDK_NGX_Parameter* ngx_capability_params() const { return ngx_capability_params_; }
  const std::string& ngx_init_error() const { return ngx_init_error_; }
#endif

 private:
  BackendRuntime(VkInstance shared_instance,
                 VkPhysicalDevice physical_device,
                 const std::array<uint8_t, VK_UUID_SIZE>& gpu_uuid,
                 bool validation_enabled,
                 bool sync_validation_enabled,
                 const RuntimeOptions& opts);
  void init_device(const RuntimeOptions& opts);
  void init_vma();
  void init_pipeline_cache(const RuntimeOptions& opts);
  void save_pipeline_cache() noexcept;
  void init_ngx(const RuntimeOptions& opts);
  void shutdown_ngx() noexcept;
  void destroy_all() noexcept;

  VkInstance instance_ = VK_NULL_HANDLE;  // borrowed from process-wide SharedVulkanInstance
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VolkDeviceTable vk_{};
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t queue_family_ = 0;
  VmaAllocator allocator_ = VK_NULL_HANDLE;
  VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
  std::string pipeline_cache_path_;

  std::unique_ptr<SlangCompiler> slang_;
  std::mutex queue_mutex_;

  std::string device_name_;
  std::string driver_version_;
  std::array<uint8_t, VK_UUID_SIZE> gpu_uuid_{};
  std::array<uint8_t, VK_UUID_SIZE> pipeline_cache_uuid_{};
  VkPhysicalDeviceLimits limits_{};
  uint32_t api_version_ = 0;
  int32_t cuda_device_index_ = -1;

  bool validation_enabled_ = false;
  bool sync_validation_enabled_ = false;
  bool has_ray_query_ = false;
  bool has_ray_tracing_pipeline_ = false;
  bool has_cuda_interop_ = false;
  bool has_dlss_rr_ = false;
  bool has_sampler_anisotropy_ = false;

#if SIMOPTICA_ENABLE_DLSS
  bool ngx_initialized_ = false;
  NVSDK_NGX_Parameter* ngx_capability_params_ = nullptr;
  std::string ngx_init_error_;
#endif
};

}  // namespace simoptica::rhi
