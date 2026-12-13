// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#include "simoptica/rhi/backend_runtime.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "simoptica/rhi/cuda_interop.hpp"
#include "simoptica/rhi/slang_compiler.hpp"
#include "simoptica/rhi/vk_check.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if SIMOPTICA_ENABLE_DLSS
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>
#endif

namespace simoptica::rhi {

namespace {

constexpr const char* kSimOpticaProjectGuid = "8c4f1d20-5e7a-4b9c-9a2e-3f6d1b8e4c01";

bool env_truthy(const char* name) {
  const char* val = std::getenv(name);
  if (!val || !*val) return false;
  return std::strcmp(val, "0") != 0 && std::strcmp(val, "false") != 0 && std::strcmp(val, "FALSE") != 0;
}

std::string uuid_to_hex(const std::array<uint8_t, VK_UUID_SIZE>& uuid) {
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (uint8_t b : uuid) {
    oss << std::setw(2) << static_cast<unsigned>(b);
  }
  return oss.str();
}

std::filesystem::path current_module_directory() {
#ifdef _WIN32
  HMODULE hm = nullptr;
  if (GetModuleHandleExW(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
          reinterpret_cast<LPCWSTR>(&current_module_directory), &hm)) {
    wchar_t buf[MAX_PATH * 4]{};
    DWORD len = GetModuleFileNameW(hm, buf, static_cast<DWORD>(std::size(buf)));
    if (len > 0) {
      return std::filesystem::path(buf).parent_path();
    }
  }
  return std::filesystem::current_path();
#else
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&current_module_directory), &info) && info.dli_fname) {
    return std::filesystem::path(info.dli_fname).parent_path();
  }
  return std::filesystem::current_path();
#endif
}

#if SIMOPTICA_ENABLE_DLSS
std::wstring utf8_to_wstring(const std::string& s) {
  return std::filesystem::path(s).wstring();
}
#endif

// ---------------------------------------------------------------------------
// Process-wide shared VkInstance (eliminates global volkLoadInstance races)
// ---------------------------------------------------------------------------
struct SharedVulkanInstance {
  VkInstance instance = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debug_messenger = VK_NULL_HANDLE;
  uint32_t api_version = 0;
  bool validation_enabled = false;
  bool sync_validation_enabled = false;
  std::atomic<uint64_t> validation_errors{0};
  mutable std::mutex msg_mutex;
  std::string last_validation_msg;

  static VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
      VkDebugUtilsMessageSeverityFlagBitsEXT severity,
      VkDebugUtilsMessageTypeFlagsEXT /*type*/,
      const VkDebugUtilsMessengerCallbackDataEXT* callback_data,
      void* user_data) {
    if (!callback_data || !callback_data->pMessage) return VK_FALSE;
    auto* self = static_cast<SharedVulkanInstance*>(user_data);
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
      if (self) {
        self->validation_errors.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(self->msg_mutex);
        self->last_validation_msg = callback_data->pMessage;
      }
      std::cerr << "[SimOptica][VVL ERROR] " << callback_data->pMessage << "\n";
    } else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
      std::cerr << "[SimOptica][VVL WARN] " << callback_data->pMessage << "\n";
    }
    return VK_FALSE;
  }

  void init(bool want_validation, const std::string& ngx_data_dir) {
    if (instance != VK_NULL_HANDLE) {
      if (want_validation && !validation_enabled) {
        throw std::runtime_error(
            "BackendRuntime: validation=True requested, but the process-wide Vulkan instance "
            "was already initialized with validation=False. Enable SIMOPTICA_VALIDATION=1 "
            "before creating the first Renderer.");
      }
      return;
    }

    SIMOPTICA_VK_CHECK(volkInitialize());
    uint32_t loader_version = volkGetInstanceVersion();
    api_version = std::min(loader_version, VK_API_VERSION_1_3);
    if (api_version < VK_API_VERSION_1_3) {
      throw std::runtime_error("SimOptica requires Vulkan loader >= 1.3.");
    }

    uint32_t avail_ext_count = 0;
    SIMOPTICA_VK_CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &avail_ext_count, nullptr));
    std::vector<VkExtensionProperties> avail_exts(avail_ext_count);
    SIMOPTICA_VK_CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &avail_ext_count, avail_exts.data()));
    std::unordered_set<std::string> avail_inst_exts;
    for (const auto& e : avail_exts) avail_inst_exts.insert(e.extensionName);

    uint32_t avail_layer_count = 0;
    SIMOPTICA_VK_CHECK(vkEnumerateInstanceLayerProperties(&avail_layer_count, nullptr));
    std::vector<VkLayerProperties> avail_layers(avail_layer_count);
    SIMOPTICA_VK_CHECK(vkEnumerateInstanceLayerProperties(&avail_layer_count, avail_layers.data()));
    std::unordered_set<std::string> avail_layer_names;
    for (const auto& l : avail_layers) avail_layer_names.insert(l.layerName);

    std::vector<std::string> inst_ext_storage;
    auto add_inst_ext = [&](const char* name) {
      if (avail_inst_exts.count(name) &&
          std::find(inst_ext_storage.begin(), inst_ext_storage.end(), name) == inst_ext_storage.end()) {
        inst_ext_storage.emplace_back(name);
      }
    };

    add_inst_ext(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
    add_inst_ext(VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME);
    add_inst_ext(VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME);

#if SIMOPTICA_ENABLE_DLSS
    {
      std::lock_guard<std::mutex> ngx_lock(BackendRuntime::global_ngx_mutex());
      NVSDK_NGX_FeatureDiscoveryInfo discovery{};
      discovery.SDKVersion = NVSDK_NGX_Version_API;
      discovery.FeatureID = NVSDK_NGX_Feature_RayReconstruction;
      discovery.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
      discovery.Identifier.v.ProjectDesc.ProjectId = kSimOpticaProjectGuid;
      discovery.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
      discovery.Identifier.v.ProjectDesc.EngineVersion = SIMOPTICA_VERSION_STRING;
      std::wstring data_path = utf8_to_wstring(
          ngx_data_dir.empty() ? (std::filesystem::temp_directory_path() / "simoptica_ngx").string()
                               : ngx_data_dir);
      discovery.ApplicationDataPath = data_path.c_str();

      uint32_t ngx_inst_ext_count = 0;
      VkExtensionProperties* ngx_inst_exts = nullptr;
      NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(
          &discovery, &ngx_inst_ext_count, &ngx_inst_exts);
      if (NVSDK_NGX_SUCCEED(r) && ngx_inst_exts) {
        for (uint32_t i = 0; i < ngx_inst_ext_count; ++i) {
          add_inst_ext(ngx_inst_exts[i].extensionName);
        }
      }
    }
#else
    (void)ngx_data_dir;
#endif

    std::vector<const char*> layers;
    bool has_val_features_ext = false;
    if (want_validation) {
      if (!avail_layer_names.count("VK_LAYER_KHRONOS_validation")) {
        throw std::runtime_error("Validation requested, but VK_LAYER_KHRONOS_validation is not installed.");
      }
      layers.push_back("VK_LAYER_KHRONOS_validation");

      // Also enumerate extensions provided directly by VK_LAYER_KHRONOS_validation (Codex M1 #12)
      uint32_t layer_ext_count = 0;
      if (vkEnumerateInstanceExtensionProperties("VK_LAYER_KHRONOS_validation", &layer_ext_count, nullptr) ==
              VK_SUCCESS &&
          layer_ext_count > 0) {
        std::vector<VkExtensionProperties> layer_exts(layer_ext_count);
        if (vkEnumerateInstanceExtensionProperties(
                "VK_LAYER_KHRONOS_validation", &layer_ext_count, layer_exts.data()) == VK_SUCCESS) {
          for (const auto& e : layer_exts) avail_inst_exts.insert(e.extensionName);
        }
      }

      add_inst_ext(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
      if (avail_inst_exts.count(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME)) {
        add_inst_ext(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
        has_val_features_ext = true;
      }
      validation_enabled = true;
      sync_validation_enabled = has_val_features_ext;
    }

    std::vector<const char*> inst_exts;
    inst_exts.reserve(inst_ext_storage.size());
    for (const auto& s : inst_ext_storage) inst_exts.push_back(s.c_str());

    VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.pApplicationName = "SimOptica";
    app_info.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app_info.pEngineName = "SimOptica";
    app_info.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app_info.apiVersion = api_version;

    VkInstanceCreateInfo inst_ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    inst_ci.pApplicationInfo = &app_info;
    inst_ci.enabledLayerCount = static_cast<uint32_t>(layers.size());
    inst_ci.ppEnabledLayerNames = layers.data();
    inst_ci.enabledExtensionCount = static_cast<uint32_t>(inst_exts.size());
    inst_ci.ppEnabledExtensionNames = inst_exts.data();

    VkDebugUtilsMessengerCreateInfoEXT dbg_ci{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    VkValidationFeatureEnableEXT val_enables[1] = {
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT,
    };
    VkValidationFeaturesEXT val_features{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    val_features.enabledValidationFeatureCount = 1;
    val_features.pEnabledValidationFeatures = val_enables;

    if (validation_enabled && avail_inst_exts.count(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
      dbg_ci.messageSeverity =
          VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
          VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
      dbg_ci.messageType =
          VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
          VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
          VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
      dbg_ci.pfnUserCallback = &SharedVulkanInstance::debug_callback;
      dbg_ci.pUserData = this;
      if (has_val_features_ext) {
        dbg_ci.pNext = &val_features;
      }
      inst_ci.pNext = &dbg_ci;
    } else if (validation_enabled && has_val_features_ext) {
      inst_ci.pNext = &val_features;
    }

    SIMOPTICA_VK_CHECK(vkCreateInstance(&inst_ci, nullptr, &instance));
    volkLoadInstanceOnly(instance);

    if (validation_enabled && vkCreateDebugUtilsMessengerEXT) {
      VkResult res = vkCreateDebugUtilsMessengerEXT(instance, &dbg_ci, nullptr, &debug_messenger);
      if (res != VK_SUCCESS) {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
        SIMOPTICA_VK_CHECK(res);
      }
    }
  }

  void destroy() noexcept {
    if (debug_messenger != VK_NULL_HANDLE && vkDestroyDebugUtilsMessengerEXT) {
      vkDestroyDebugUtilsMessengerEXT(instance, debug_messenger, nullptr);
      debug_messenger = VK_NULL_HANDLE;
    }
    if (instance != VK_NULL_HANDLE) {
      vkDestroyInstance(instance, nullptr);
      instance = VK_NULL_HANDLE;
    }
    validation_enabled = false;
    sync_validation_enabled = false;
  }
};

std::mutex g_registry_mutex;
SharedVulkanInstance g_vk_instance;
std::unordered_map<std::string, std::shared_ptr<BackendRuntime>> g_runtimes;
std::unordered_map<std::string, std::weak_ptr<BackendRuntime>> g_live_weak;
bool g_shutting_down = false;

}  // namespace

std::mutex& BackendRuntime::global_ngx_mutex() {
  static std::mutex m;
  return m;
}

std::string BackendRuntime::resolve_default_shader_dir() {
  std::error_code ec;
  if (const char* env_dir = std::getenv("SIMOPTICA_SHADER_DIR"); env_dir && env_dir[0] != '\0') {
    std::filesystem::path p(env_dir);
    if (std::filesystem::is_directory(p, ec)) {
      return p.string();
    }
  }
  auto bundled = current_module_directory() / "shaders";
  if (std::filesystem::is_directory(bundled, ec)) {
    return bundled.string();
  }
  return SIMOPTICA_DEFAULT_SHADER_DIR;
}

std::shared_ptr<BackendRuntime> BackendRuntime::acquire(const RuntimeOptions& opts) {
  RuntimeOptions effective = opts;
  if (env_truthy("SIMOPTICA_VALIDATION") || env_truthy("VIBOT_VALIDATION")) {
    effective.enable_validation = true;
  }

  std::lock_guard<std::mutex> lock(g_registry_mutex);
  if (g_shutting_down) {
    throw std::runtime_error("BackendRuntime::acquire called while runtime is shutting down.");
  }

  g_vk_instance.init(effective.enable_validation, effective.ngx_data_dir);

  // Resolve canonical physical device & UUID BEFORE registry lookup (Spec 3 / Codex #7, #22)
  uint32_t pd_count = 0;
  SIMOPTICA_VK_CHECK(vkEnumeratePhysicalDevices(g_vk_instance.instance, &pd_count, nullptr));
  if (pd_count == 0) {
    throw std::runtime_error("No Vulkan physical devices found.");
  }
  std::vector<VkPhysicalDevice> pds(pd_count);
  SIMOPTICA_VK_CHECK(vkEnumeratePhysicalDevices(g_vk_instance.instance, &pd_count, pds.data()));

  bool match_cuda_uuid = false;
  std::array<uint8_t, VK_UUID_SIZE> target_uuid{};
  if (effective.cuda_device >= 0) {
    if (!get_cuda_device_uuid(effective.cuda_device, target_uuid.data())) {
      throw std::runtime_error(
          "BackendRuntime: explicit cuda_device=" + std::to_string(effective.cuda_device) +
          " could not be resolved to a CUDA GPU UUID (invalid device index or CUDA interop disabled).");
    }
    match_cuda_uuid = true;
  }

  VkPhysicalDevice chosen_pd = VK_NULL_HANDLE;
  std::array<uint8_t, VK_UUID_SIZE> chosen_uuid{};
  int best_score = -1;
  for (VkPhysicalDevice pd : pds) {
    VkPhysicalDeviceIDProperties id_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &id_props;
    vkGetPhysicalDeviceProperties2(pd, &props2);

    int score = -1;
    if (match_cuda_uuid) {
      if (std::memcmp(id_props.deviceUUID, target_uuid.data(), VK_UUID_SIZE) == 0) {
        score = 10000;
      }
    } else {
      score = 0;
      if (props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 1000;
      if (props2.properties.vendorID == 0x10DE) score += 200;
    }

    if (score > best_score) {
      best_score = score;
      chosen_pd = pd;
      std::memcpy(chosen_uuid.data(), id_props.deviceUUID, VK_UUID_SIZE);
    }
  }
  if (chosen_pd == VK_NULL_HANDLE) {
    throw std::runtime_error("BackendRuntime: no Vulkan physical device matched requested GPU UUID.");
  }

  const std::string uuid_key = uuid_to_hex(chosen_uuid);
  if (auto it = g_runtimes.find(uuid_key); it != g_runtimes.end() && it->second) {
    return it->second;
  }
  if (auto wit = g_live_weak.find(uuid_key); wit != g_live_weak.end()) {
    if (auto existing = wit->second.lock()) {
      g_runtimes[uuid_key] = existing;
      return existing;
    }
  }

  auto rt = std::shared_ptr<BackendRuntime>(new BackendRuntime(
      g_vk_instance.instance, chosen_pd, chosen_uuid, g_vk_instance.validation_enabled,
      g_vk_instance.sync_validation_enabled, effective));
  g_runtimes[uuid_key] = rt;
  g_live_weak[uuid_key] = rt;
  return rt;
}

void BackendRuntime::shutdown_all() noexcept {
  std::unordered_map<std::string, std::shared_ptr<BackendRuntime>> local;
  bool can_destroy_instance = false;
  {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    g_shutting_down = true;
    local.swap(g_runtimes);
  }

  // Destroy owned cached runtimes outside lock
  local.clear();

  {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    bool any_live = false;
    for (auto it = g_live_weak.begin(); it != g_live_weak.end();) {
      if (it->second.expired()) {
        it = g_live_weak.erase(it);
      } else {
        any_live = true;
        ++it;
      }
    }
    can_destroy_instance = !any_live;
    if (can_destroy_instance) {
      g_vk_instance.destroy();
    }
    g_shutting_down = false;
  }
}

BackendRuntime::BackendRuntime(VkInstance shared_instance,
                               VkPhysicalDevice physical_device,
                               const std::array<uint8_t, VK_UUID_SIZE>& gpu_uuid,
                               bool validation_enabled,
                               bool sync_validation_enabled,
                               const RuntimeOptions& opts)
    : instance_(shared_instance),
      physical_device_(physical_device),
      gpu_uuid_(gpu_uuid),
      api_version_(g_vk_instance.api_version),
      validation_enabled_(validation_enabled),
      sync_validation_enabled_(sync_validation_enabled) {
  try {
    init_device(opts);
    init_vma();
    init_pipeline_cache(opts);
    slang_ = std::make_unique<SlangCompiler>(resolve_default_shader_dir());
    init_ngx(opts);
  } catch (...) {
    destroy_all();
    throw;
  }
}

BackendRuntime::~BackendRuntime() noexcept { destroy_all(); }

void BackendRuntime::destroy_all() noexcept {
  wait_idle_noexcept();
  save_pipeline_cache();
  shutdown_ngx();
  slang_.reset();

  if (pipeline_cache_ != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) {
    vk_.vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
    pipeline_cache_ = VK_NULL_HANDLE;
  }
  if (allocator_ != VK_NULL_HANDLE) {
    vmaDestroyAllocator(allocator_);
    allocator_ = VK_NULL_HANDLE;
  }
  if (device_ != VK_NULL_HANDLE) {
    vk_.vkDestroyDevice(device_, nullptr);
    device_ = VK_NULL_HANDLE;
  }
}

uint64_t BackendRuntime::validation_error_count() const {
  return g_vk_instance.validation_errors.load(std::memory_order_relaxed);
}

void BackendRuntime::reset_validation_error_count() {
  g_vk_instance.validation_errors.store(0, std::memory_order_relaxed);
}

std::string BackendRuntime::last_validation_message() const {
  std::lock_guard<std::mutex> lock(g_vk_instance.msg_mutex);
  return g_vk_instance.last_validation_msg;
}

void BackendRuntime::wait_idle() {
  std::lock_guard<std::mutex> lock(queue_mutex_);
  if (device_ != VK_NULL_HANDLE) {
    SIMOPTICA_VK_CHECK(vk_.vkDeviceWaitIdle(device_));
  }
}

void BackendRuntime::wait_idle_noexcept() noexcept {
  try {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (device_ != VK_NULL_HANDLE && vk_.vkDeviceWaitIdle) {
      vk_.vkDeviceWaitIdle(device_);
    }
  } catch (...) {
  }
}

DeviceInfo BackendRuntime::device_info() const {
  DeviceInfo info;
  info.device_name = device_name_;
  info.driver_version = driver_version_;
  info.gpu_uuid_hex = uuid_to_hex(gpu_uuid_);
  info.api_version = api_version_;
  info.has_ray_query = has_ray_query_;
  info.has_ray_tracing_pipeline = has_ray_tracing_pipeline_;
  info.has_cuda_interop = has_cuda_interop_;
  info.has_dlss_rr = has_dlss_rr_;
#if SIMOPTICA_ENABLE_DLSS
  info.dlss_status = has_dlss_rr_ ? "ready" : ngx_init_error_;
#else
  info.dlss_status = "disabled_at_build";
#endif
  info.validation_enabled = validation_enabled_;
  info.sync_validation_enabled = sync_validation_enabled_;
  info.validation_error_count = validation_error_count();
  return info;
}

void BackendRuntime::init_device(const RuntimeOptions& opts) {
  VkPhysicalDeviceDriverProperties drv_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  props2.pNext = &drv_props;
  vkGetPhysicalDeviceProperties2(physical_device_, &props2);

  device_name_ = props2.properties.deviceName;
  driver_version_ = drv_props.driverInfo;
  limits_ = props2.properties.limits;
  std::memcpy(pipeline_cache_uuid_.data(), props2.properties.pipelineCacheUUID, VK_UUID_SIZE);
  cuda_device_index_ = find_cuda_device_by_uuid(gpu_uuid_.data());

  uint32_t qf_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qf_count, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(qf_count);
  vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qf_count, qfs.data());

  bool found_qf = false;
  for (uint32_t i = 0; i < qf_count; ++i) {
    if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
        (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
      queue_family_ = i;
      found_qf = true;
      break;
    }
  }
  if (!found_qf) {
    throw std::runtime_error("No Vulkan queue family supporting both Graphics and Compute found.");
  }

  uint32_t dev_ext_count = 0;
  SIMOPTICA_VK_CHECK(vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &dev_ext_count, nullptr));
  std::vector<VkExtensionProperties> avail_dev_exts(dev_ext_count);
  SIMOPTICA_VK_CHECK(vkEnumerateDeviceExtensionProperties(
      physical_device_, nullptr, &dev_ext_count, avail_dev_exts.data()));
  std::unordered_set<std::string> dev_ext_set;
  for (const auto& e : avail_dev_exts) dev_ext_set.insert(e.extensionName);

  std::vector<std::string> dev_ext_storage;
  auto add_dev_ext = [&](const char* name, bool required) -> bool {
    if (dev_ext_set.count(name)) {
      if (std::find(dev_ext_storage.begin(), dev_ext_storage.end(), name) == dev_ext_storage.end()) {
        dev_ext_storage.emplace_back(name);
      }
      return true;
    }
    if (required) {
      throw std::runtime_error(std::string("Missing required Vulkan device extension: ") + name);
    }
    return false;
  };

  add_dev_ext(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME, true);
  add_dev_ext(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, true);
  add_dev_ext(VK_KHR_RAY_QUERY_EXTENSION_NAME, true);
  bool has_rt_pipe_ext = add_dev_ext(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, false);
  add_dev_ext(VK_KHR_SPIRV_1_4_EXTENSION_NAME, false);
  add_dev_ext(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME, false);

  // Explicit external buffer & external timeline semaphore capability queries (Codex #24)
  bool ext_mem_ok = false;
  bool ext_sem_ok = false;
  if (SIMOPTICA_ENABLE_CUDA_INTEROP) {
    add_dev_ext(VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME, false);
    add_dev_ext(VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME, false);
    add_dev_ext(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME, false);
    add_dev_ext(VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME, false);
#ifdef _WIN32
    ext_mem_ok = add_dev_ext(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, false);
    ext_sem_ok = add_dev_ext(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME, false);
    constexpr auto kMemHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    constexpr auto kSemHandleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
    ext_mem_ok = add_dev_ext(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, false);
    ext_sem_ok = add_dev_ext(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME, false);
    constexpr auto kMemHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    constexpr auto kSemHandleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif
    if (ext_mem_ok && ext_sem_ok) {
      VkPhysicalDeviceExternalBufferInfo ebi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
      ebi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
      ebi.handleType = kMemHandleType;
      VkExternalBufferProperties ebp{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
      vkGetPhysicalDeviceExternalBufferProperties(physical_device_, &ebi, &ebp);
      ext_mem_ok = (ebp.externalMemoryProperties.externalMemoryFeatures &
                    VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0;

      VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
      stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
      VkPhysicalDeviceExternalSemaphoreInfo esi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
      esi.pNext = &stci;
      esi.handleType = kSemHandleType;
      VkExternalSemaphoreProperties esp{VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
      vkGetPhysicalDeviceExternalSemaphoreProperties(physical_device_, &esi, &esp);
      ext_sem_ok = (esp.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) != 0;
    }
  }
  has_cuda_interop_ = (SIMOPTICA_ENABLE_CUDA_INTEROP != 0) && ext_mem_ok && ext_sem_ok && (cuda_device_index_ >= 0);

#if SIMOPTICA_ENABLE_DLSS
  {
    std::lock_guard<std::mutex> ngx_lock(global_ngx_mutex());
    NVSDK_NGX_FeatureDiscoveryInfo discovery{};
    discovery.SDKVersion = NVSDK_NGX_Version_API;
    discovery.FeatureID = NVSDK_NGX_Feature_RayReconstruction;
    discovery.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
    discovery.Identifier.v.ProjectDesc.ProjectId = kSimOpticaProjectGuid;
    discovery.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
    discovery.Identifier.v.ProjectDesc.EngineVersion = SIMOPTICA_VERSION_STRING;
    std::wstring data_path = utf8_to_wstring(
        opts.ngx_data_dir.empty() ? (std::filesystem::temp_directory_path() / "simoptica_ngx").string()
                                  : opts.ngx_data_dir);
    discovery.ApplicationDataPath = data_path.c_str();

    uint32_t ngx_dev_ext_count = 0;
    VkExtensionProperties* ngx_dev_exts = nullptr;
    NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(
        instance_, physical_device_, &discovery, &ngx_dev_ext_count, &ngx_dev_exts);
    if (NVSDK_NGX_SUCCEED(r) && ngx_dev_exts) {
      for (uint32_t i = 0; i < ngx_dev_ext_count; ++i) {
        add_dev_ext(ngx_dev_exts[i].extensionName, false);
      }
    }
  }
#else
  (void)opts;
#endif

  VkPhysicalDeviceVulkan12Features avail_vk12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan13Features avail_vk13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceAccelerationStructureFeaturesKHR avail_as{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
  VkPhysicalDeviceRayQueryFeaturesKHR avail_rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  VkPhysicalDeviceRayTracingPipelineFeaturesKHR avail_rtp{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
  VkPhysicalDeviceFeatures2 avail_f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};

  avail_f2.pNext = &avail_vk12;
  avail_vk12.pNext = &avail_vk13;
  avail_vk13.pNext = &avail_as;
  avail_as.pNext = &avail_rq;
  if (has_rt_pipe_ext) avail_rq.pNext = &avail_rtp;
  vkGetPhysicalDeviceFeatures2(physical_device_, &avail_f2);

  auto require_feat = [](VkBool32 flag, const char* name) {
    if (!flag) {
      throw std::runtime_error(std::string("Required Vulkan feature not supported by GPU: ") + name);
    }
  };
  require_feat(avail_vk12.bufferDeviceAddress, "bufferDeviceAddress");
  require_feat(avail_vk12.descriptorIndexing, "descriptorIndexing");
  require_feat(avail_vk12.shaderSampledImageArrayNonUniformIndexing,
               "shaderSampledImageArrayNonUniformIndexing");
  require_feat(avail_vk12.timelineSemaphore, "timelineSemaphore");
  require_feat(avail_vk12.scalarBlockLayout, "scalarBlockLayout");
  require_feat(avail_f2.features.shaderInt64, "shaderInt64");
  require_feat(avail_vk13.dynamicRendering, "dynamicRendering");
  require_feat(avail_vk13.synchronization2, "synchronization2");
  require_feat(avail_as.accelerationStructure, "accelerationStructure");
  require_feat(avail_rq.rayQuery, "rayQuery");

  has_ray_query_ = true;
  has_ray_tracing_pipeline_ = has_rt_pipe_ext && (avail_rtp.rayTracingPipeline == VK_TRUE);
  has_sampler_anisotropy_ = (avail_f2.features.samplerAnisotropy == VK_TRUE);

  VkPhysicalDeviceVulkan12Features en_vk12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  en_vk12.bufferDeviceAddress = VK_TRUE;
  en_vk12.descriptorIndexing = VK_TRUE;
  en_vk12.timelineSemaphore = VK_TRUE;
  en_vk12.scalarBlockLayout = VK_TRUE;
  en_vk12.runtimeDescriptorArray = avail_vk12.runtimeDescriptorArray;
  en_vk12.descriptorBindingPartiallyBound = avail_vk12.descriptorBindingPartiallyBound;
  en_vk12.descriptorBindingVariableDescriptorCount = avail_vk12.descriptorBindingVariableDescriptorCount;
  en_vk12.shaderSampledImageArrayNonUniformIndexing = avail_vk12.shaderSampledImageArrayNonUniformIndexing;
  en_vk12.shaderStorageBufferArrayNonUniformIndexing = avail_vk12.shaderStorageBufferArrayNonUniformIndexing;
  en_vk12.shaderFloat16 = avail_vk12.shaderFloat16;
  en_vk12.shaderInt8 = avail_vk12.shaderInt8;
  en_vk12.storageBuffer8BitAccess = avail_vk12.storageBuffer8BitAccess;
  en_vk12.uniformAndStorageBuffer8BitAccess = avail_vk12.uniformAndStorageBuffer8BitAccess;
  en_vk12.hostQueryReset = avail_vk12.hostQueryReset;

  VkPhysicalDeviceVulkan13Features en_vk13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  en_vk13.dynamicRendering = VK_TRUE;
  en_vk13.synchronization2 = VK_TRUE;
  en_vk13.maintenance4 = avail_vk13.maintenance4;
  en_vk13.shaderDemoteToHelperInvocation = avail_vk13.shaderDemoteToHelperInvocation;

  VkPhysicalDeviceAccelerationStructureFeaturesKHR en_as{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
  en_as.accelerationStructure = VK_TRUE;
  en_as.descriptorBindingAccelerationStructureUpdateAfterBind =
      avail_as.descriptorBindingAccelerationStructureUpdateAfterBind;

  VkPhysicalDeviceRayQueryFeaturesKHR en_rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  en_rq.rayQuery = VK_TRUE;

  VkPhysicalDeviceRayTracingPipelineFeaturesKHR en_rtp{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
  en_rtp.rayTracingPipeline = has_ray_tracing_pipeline_ ? VK_TRUE : VK_FALSE;

  VkPhysicalDeviceFeatures2 en_f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  en_f2.features.shaderInt64 = avail_f2.features.shaderInt64;
  en_f2.features.shaderInt16 = avail_f2.features.shaderInt16;
  en_f2.features.samplerAnisotropy = avail_f2.features.samplerAnisotropy;
  en_f2.features.fragmentStoresAndAtomics = avail_f2.features.fragmentStoresAndAtomics;
  en_f2.features.vertexPipelineStoresAndAtomics = avail_f2.features.vertexPipelineStoresAndAtomics;
  en_f2.features.shaderStorageImageReadWithoutFormat = avail_f2.features.shaderStorageImageReadWithoutFormat;
  en_f2.features.shaderStorageImageWriteWithoutFormat = avail_f2.features.shaderStorageImageWriteWithoutFormat;
  en_f2.pNext = &en_vk12;
  en_vk12.pNext = &en_vk13;
  en_vk13.pNext = &en_as;
  en_as.pNext = &en_rq;
  if (has_ray_tracing_pipeline_) en_rq.pNext = &en_rtp;

  float q_prio = 1.0f;
  VkDeviceQueueCreateInfo q_ci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  q_ci.queueFamilyIndex = queue_family_;
  q_ci.queueCount = 1;
  q_ci.pQueuePriorities = &q_prio;

  std::vector<const char*> dev_exts;
  dev_exts.reserve(dev_ext_storage.size());
  for (const auto& s : dev_ext_storage) dev_exts.push_back(s.c_str());

  VkDeviceCreateInfo dev_ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dev_ci.pNext = &en_f2;
  dev_ci.queueCreateInfoCount = 1;
  dev_ci.pQueueCreateInfos = &q_ci;
  dev_ci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
  dev_ci.ppEnabledExtensionNames = dev_exts.data();

  SIMOPTICA_VK_CHECK(vkCreateDevice(physical_device_, &dev_ci, nullptr, &device_));
  // Per-device VolkDeviceTable dispatch (never clobbers global device pointers; Codex #6)
  volkLoadDeviceTable(&vk_, device_);
  vk_.vkGetDeviceQueue(device_, queue_family_, 0, &queue_);
}

void BackendRuntime::init_vma() {
  VmaVulkanFunctions vma_fns{};
  vma_fns.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
  vma_fns.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

  VmaAllocatorCreateInfo vma_ci{};
  vma_ci.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
  vma_ci.vulkanApiVersion = api_version_;
  vma_ci.physicalDevice = physical_device_;
  vma_ci.device = device_;
  vma_ci.instance = instance_;
  vma_ci.pVulkanFunctions = &vma_fns;

  SIMOPTICA_VK_CHECK(vmaCreateAllocator(&vma_ci, &allocator_));
}

void BackendRuntime::init_pipeline_cache(const RuntimeOptions& opts) {
  std::filesystem::path cache_dir = opts.pipeline_cache_dir.empty()
      ? (std::filesystem::temp_directory_path() / "simoptica_pipeline_cache")
      : std::filesystem::path(opts.pipeline_cache_dir);
  std::error_code ec;
  std::filesystem::create_directories(cache_dir, ec);

  const std::string fname = "simoptica_" + uuid_to_hex(gpu_uuid_) + "_" +
                            uuid_to_hex(pipeline_cache_uuid_) + ".vkcache";
  pipeline_cache_path_ = (cache_dir / fname).string();

  std::vector<char> initial_data;
  if (std::filesystem::is_regular_file(pipeline_cache_path_, ec)) {
    std::ifstream ifs(pipeline_cache_path_, std::ios::binary | std::ios::ate);
    if (ifs) {
      const auto sz = ifs.tellg();
      if (sz > 0 && sz < (64 * 1024 * 1024)) {
        initial_data.resize(static_cast<size_t>(sz));
        ifs.seekg(0);
        if (!ifs.read(initial_data.data(), sz)) {
          initial_data.clear();
        }
      }
    }
  }

  VkPipelineCacheCreateInfo cache_ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  cache_ci.initialDataSize = initial_data.size();
  cache_ci.pInitialData = initial_data.empty() ? nullptr : initial_data.data();
  SIMOPTICA_VK_CHECK(vk_.vkCreatePipelineCache(device_, &cache_ci, nullptr, &pipeline_cache_));
}

void BackendRuntime::save_pipeline_cache() noexcept {
  if (pipeline_cache_ == VK_NULL_HANDLE || device_ == VK_NULL_HANDLE || pipeline_cache_path_.empty()) {
    return;
  }
  try {
    size_t sz = 0;
    if (vk_.vkGetPipelineCacheData(device_, pipeline_cache_, &sz, nullptr) != VK_SUCCESS || sz == 0) {
      return;
    }
    std::vector<char> data(sz);
    if (vk_.vkGetPipelineCacheData(device_, pipeline_cache_, &sz, data.data()) != VK_SUCCESS || sz == 0) {
      return;
    }
    std::string tmp_path = pipeline_cache_path_ + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (ofs) {
      ofs.write(data.data(), static_cast<std::streamsize>(sz));
      ofs.close();
      std::error_code ec;
      std::filesystem::rename(tmp_path, pipeline_cache_path_, ec);
    }
  } catch (...) {
  }
}

void BackendRuntime::init_ngx(const RuntimeOptions& opts) {
#if SIMOPTICA_ENABLE_DLSS
  std::lock_guard<std::mutex> lock(global_ngx_mutex());

  std::filesystem::path data_dir = opts.ngx_data_dir.empty()
      ? (std::filesystem::temp_directory_path() / "simoptica_ngx")
      : std::filesystem::path(opts.ngx_data_dir);
  std::error_code ec;
  std::filesystem::create_directories(data_dir, ec);
  std::wstring data_path_w = data_dir.wstring();

  std::filesystem::path mod_dir = current_module_directory();
  std::wstring mod_dir_w = mod_dir.wstring();
  const wchar_t* search_paths[1] = {mod_dir_w.c_str()};

  NVSDK_NGX_FeatureCommonInfo common_info{};
  common_info.PathListInfo.Path = search_paths;
  common_info.PathListInfo.Length = 1;
  common_info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;
  common_info.LoggingInfo.DisableOtherLoggingSinks = false;

  NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_Init_with_ProjectID(
      kSimOpticaProjectGuid,
      NVSDK_NGX_ENGINE_TYPE_CUSTOM,
      SIMOPTICA_VERSION_STRING,
      data_path_w.c_str(),
      instance_,
      physical_device_,
      device_,
      vkGetInstanceProcAddr,
      vkGetDeviceProcAddr,
      &common_info,
      NVSDK_NGX_Version_API);

  if (NVSDK_NGX_FAILED(r)) {
    ngx_init_error_ = "NVSDK_NGX_VULKAN_Init_with_ProjectID failed (code=" +
                      std::to_string(static_cast<unsigned>(r)) + ")";
    has_dlss_rr_ = false;
    return;
  }
  ngx_initialized_ = true;

  r = NVSDK_NGX_VULKAN_GetCapabilityParameters(&ngx_capability_params_);
  if (NVSDK_NGX_FAILED(r) || !ngx_capability_params_) {
    ngx_init_error_ = "NVSDK_NGX_VULKAN_GetCapabilityParameters failed";
    has_dlss_rr_ = false;
    return;
  }

  int rr_avail = 0;
  r = ngx_capability_params_->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &rr_avail);
  if (NVSDK_NGX_FAILED(r) || rr_avail == 0) {
    int needs_driver = 0;
    ngx_capability_params_->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver, &needs_driver);
    ngx_init_error_ = "DLSS-RR not available on this device/driver (needs_updated_driver=" +
                      std::to_string(needs_driver) + ")";
    has_dlss_rr_ = false;
    return;
  }

  has_dlss_rr_ = true;
#else
  (void)opts;
  has_dlss_rr_ = false;
#endif
}

void BackendRuntime::shutdown_ngx() noexcept {
#if SIMOPTICA_ENABLE_DLSS
  try {
    std::lock_guard<std::mutex> lock(global_ngx_mutex());
    if (ngx_capability_params_) {
      NVSDK_NGX_VULKAN_DestroyParameters(ngx_capability_params_);
      ngx_capability_params_ = nullptr;
    }
    if (ngx_initialized_ && device_ != VK_NULL_HANDLE) {
      NVSDK_NGX_VULKAN_Shutdown1(device_);
      ngx_initialized_ = false;
    }
    has_dlss_rr_ = false;
  } catch (...) {
  }
#endif
}

}  // namespace simoptica::rhi
