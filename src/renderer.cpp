// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#include "simoptica/renderer.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <unordered_set>

#include "simoptica/rhi/slang_compiler.hpp"
#include "simoptica/rhi/vk_check.hpp"

namespace simoptica {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

float half_to_float(uint16_t h) {
  uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x03FFu;
  uint32_t bits = 0;
  if (e == 0) {
    if (m == 0) {
      bits = s;
    } else {
      e = 127 - 14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        e -= 1;
      }
      m &= 0x03FFu;
      bits = s | (e << 23) | (m << 13);
    }
  } else if (e == 31) {
    bits = s | 0x7F800000u | (m << 13);
  } else {
    bits = s | ((e + (127 - 15)) << 23) | (m << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

float halton(uint32_t index, uint32_t base) {
  float f = 1.0f;
  float r = 0.0f;
  uint32_t i = index;
  while (i > 0) {
    f /= static_cast<float>(base);
    r += f * static_cast<float>(i % base);
    i /= base;
  }
  return r;
}

glm::mat4 build_pinhole_projection(const CameraSpec& cam) {
  // Camera space: +X right, +Y up, -Z forward. Maps to Vulkan NDC: X in [-1,1], Y in [-1,1] (Y down), Z in [0,1].
  const float W = static_cast<float>(cam.width);
  const float H = static_cast<float>(cam.height);
  const float n = std::max(cam.near_plane, 1e-4f);
  const float f = std::max(cam.far_plane, n + 1e-2f);

  glm::mat4 P(0.0f);
  P[0][0] = 2.0f * cam.fx / W;
  P[1][0] = -2.0f * cam.skew / W;
  P[2][0] = 1.0f - 2.0f * cam.cx / W;

  P[1][1] = -2.0f * cam.fy / H;
  P[2][1] = 1.0f - 2.0f * cam.cy / H;

  P[2][2] = -f / (f - n);
  P[3][2] = -(f * n) / (f - n);
  P[2][3] = -1.0f;
  return P;
}

struct ProbePushConstants {
  uint32_t width;
  uint32_t height;
  uint32_t view_index;
  uint32_t frame_index;
};

VkPipeline create_compute_pipeline(const rhi::BackendRuntime& rt,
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
  VkResult res = rt.vk().vkCreateComputePipelines(rt.device(), rt.pipeline_cache(), 1, &ci, nullptr, &pipe);
  rt.vk().vkDestroyShaderModule(rt.device(), mod, nullptr);
  SIMOPTICA_VK_CHECK(res);
  return pipe;
}

struct StagedSlotLayouts {
  VkImageLayout color_hdr = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout denoised_hdr = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout diffuse_albedo = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout specular_albedo = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout normal_roughness = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout depth = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout motion_vectors = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout specular_hit_dist = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout visibility = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout aov_material = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout aov_irradiance = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout aov_base_color = VK_IMAGE_LAYOUT_UNDEFINED;
};

constexpr uint32_t kMaxSupportedSurfaceIndex = 64u;

}  // namespace

void CudaViewLease::sync_on_stream(void* cuda_stream) const {
  if (timeline_sem && timeline_value > 0) {
    timeline_sem->wait_on_stream(timeline_value, cuda_stream);
  }
  if (buffer) {
    buffer->record_consumer_stream(cuda_stream);
  }
}

namespace {
std::atomic<uint64_t> g_next_renderer_id{1};

uint32_t fnv1a_32(const std::string& s) {
  uint32_t h = 2166136261u;
  for (unsigned char c : s) {
    h ^= static_cast<uint32_t>(c);
    h *= 16777619u;
  }
  return h;
}

bool is_valid_camera_pose(const std::array<float, 16>& m) {
  for (float v : m) {
    if (!std::isfinite(v)) return false;
  }
  if (std::abs(m[3]) > 1e-4f || std::abs(m[7]) > 1e-4f || std::abs(m[11]) > 1e-4f ||
      std::abs(m[15] - 1.0f) > 1e-4f) {
    return false;
  }
  glm::mat3 m3(m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]);
  return std::abs(glm::determinant(m3)) > 1e-12f;
}
}  // namespace

Renderer::Renderer(const RendererConfig& config)
    : config_(config), renderer_id_(g_next_renderer_id.fetch_add(1, std::memory_order_relaxed)) {
  if (!std::isfinite(config_.missing_normal_crease_deg) || config_.missing_normal_crease_deg < 0.0f ||
      config_.missing_normal_crease_deg > 180.0f) {
    throw std::invalid_argument(
        "Renderer: missing_normal_crease_deg must be finite and in [0, 180].");
  }
  effective_shader_dir_ =
      config_.shader_dir.empty() ? rhi::BackendRuntime::resolve_default_shader_dir() : config_.shader_dir;

  rhi::RuntimeOptions rt_opts;
  rt_opts.cuda_device = config_.cuda_device;
  rt_opts.enable_validation = config_.enable_validation;
  rt_opts.pipeline_cache_dir = config_.pipeline_cache_dir;
  rt_opts.ngx_data_dir = config_.ngx_data_dir;

  rt_ = rhi::BackendRuntime::acquire(rt_opts);

  if (config_.require_dlss && config_.denoiser == DenoiserMode::Off) {
    throw std::invalid_argument(
        "Renderer: require_dlss=True conflicts with RendererConfig.denoiser=OFF.");
  }
  if (config_.require_dlss && !rt_->has_dlss_rr()) {
    throw std::runtime_error(
        "Renderer: require_dlss=True was requested, but DLSS-RR is unavailable on this build/device.");
  }

  const bool use_ext_sem = config_.enable_cuda_interop && rt_->has_cuda_interop();
  ring_ = std::make_unique<rhi::CommandRing>(*rt_, 2, use_ext_sem);
  if (use_ext_sem) {
    cuda_ext_sem_ = std::make_shared<rhi::CudaExternalTimelineSemaphore>(
        rt_, ring_->timeline_semaphore());
  }

  scene_ = std::make_unique<scene::SceneManager>(
      rt_, config_.missing_normal_mode, config_.missing_normal_crease_deg);
  pbr_exec_ = std::make_unique<pipeline::PbrPipelineExecutor>(rt_, effective_shader_dir_);
  scene_globals_ubo_ = rhi::Buffer(
      *rt_, sizeof(GpuSceneGlobals), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
      VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
}

Renderer::~Renderer() noexcept {
  std::lock_guard<std::mutex> lock(api_mutex_);
  close_locked(/*noexcept_mode=*/true);
}

void Renderer::ensure_open_locked() const {
  if (state_ != State::Open || !rt_) {
    throw std::runtime_error("Renderer is closed or faulted.");
  }
}

void Renderer::close() {
  std::lock_guard<std::mutex> lock(api_mutex_);
  close_locked(/*noexcept_mode=*/false);
}

void Renderer::close_locked(bool noexcept_mode) {
  if (state_ == State::Closed) return;
  state_ = State::Closing;

  try {
    cancel_pending_locked(noexcept_mode);
    if (cuda_ext_sem_) cuda_ext_sem_->drain_waits();
    if (ring_) {
      if (noexcept_mode) ring_->wait_all_noexcept();
      else ring_->wait_all();
    }
    if (rt_) {
      if (noexcept_mode) rt_->wait_idle_noexcept();
      else rt_->wait_idle();
    }
  } catch (const std::exception& e) {
    state_ = State::Faulted;
    if (!noexcept_mode) throw;
    std::cerr << "[SimOptica] error while draining GPU during close: " << e.what() << "\n";
  } catch (...) {
    state_ = State::Faulted;
    if (!noexcept_mode) throw;
  }

  camera_slots_.clear();
  destroy_probe_pipelines(probe_);
  pbr_exec_.reset();
  scene_.reset();
  scene_globals_ubo_.reset();
  output_rgb_cuda_.clear();
  output_rgb_vma_.clear();
  staging_rgb_.clear();
  last_batch_cuda_views_.clear();
  output_view_count_ = 0;
  output_width_ = 0;
  output_height_ = 0;
  cuda_ext_sem_.reset();
  ring_.reset();
  rt_.reset();
  if (state_ != State::Faulted) state_ = State::Closed;
}

bool Renderer::is_closed() const {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return state_ == State::Closed || state_ == State::Faulted;
}

DeviceInfo Renderer::device_info() const {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  return rt_->device_info();
}

RendererStats Renderer::stats() const {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return stats_;
}

void Renderer::reset_stats() {
  std::lock_guard<std::mutex> lock(api_mutex_);
  stats_ = {};
}

void Renderer::wait_idle() {
  std::lock_guard<std::mutex> lock(api_mutex_);
  if (state_ != State::Open) return;
  if (ring_) ring_->wait_all();
  for (const auto& buf : output_rgb_cuda_) {
    if (buf) buf->wait_consumer_complete();
  }
  if (cuda_ext_sem_) cuda_ext_sem_->drain_waits();
}

void Renderer::reset_history(const std::string& camera_id) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  if (camera_id.empty()) {
    for (auto& [_, slot] : camera_slots_) {
      if (slot) {
        slot->needs_reset = true;
        slot->history_frames = 0;
        slot->has_prev_camera = false;
        slot->prev_instance_models.clear();
        slot->prev_mesh_topology_rev.clear();
        slot->prev_mesh_vertex_rev.clear();
      }
    }
  } else if (auto it = camera_slots_.find(camera_id); it != camera_slots_.end() && it->second) {
    it->second->needs_reset = true;
    it->second->history_frames = 0;
    it->second->has_prev_camera = false;
    it->second->prev_instance_models.clear();
    it->second->prev_mesh_topology_rev.clear();
    it->second->prev_mesh_vertex_rev.clear();
  }
}

uint64_t Renderer::camera_history_frames(const std::string& camera_id) const {
  std::lock_guard<std::mutex> lock(api_mutex_);
  auto it = camera_slots_.find(camera_id);
  if (it == camera_slots_.end() || !it->second) return 0;
  return it->second->history_frames;
}

// ---------------------------------------------------------------------------
// Scene API forwards (serialized under api_mutex_)
// ---------------------------------------------------------------------------
TextureId Renderer::create_texture(const uint8_t* pixels, uint32_t w, uint32_t h, uint32_t ch, bool srgb) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  return scene_->create_texture(pixels, w, h, ch, srgb);
}
void Renderer::update_texture(TextureId id, const uint8_t* pixels, uint32_t w, uint32_t h, uint32_t ch) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->update_texture(id, pixels, w, h, ch);
}
void Renderer::destroy_texture(TextureId id) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->destroy_texture(id);
}
MaterialId Renderer::create_material(const MaterialSpec& spec) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  return scene_->create_material(spec);
}
void Renderer::update_material(MaterialId id, const MaterialSpec& spec) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->update_material(id, spec);
}
void Renderer::destroy_material(MaterialId id) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->destroy_material(id);
}
std::vector<MeshId> Renderer::load_glb(const std::string& path) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  return scene_->load_glb(path);
}
MeshId Renderer::add_mesh(const std::vector<GpuVertex>& vertices,
                          const std::vector<uint32_t>& indices,
                          MaterialId material_id,
                          bool dynamic) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  return scene_->add_mesh(vertices, indices, material_id, dynamic);
}
void Renderer::update_mesh_vertices(MeshId id, const float* positions, const float* normals, uint32_t count) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->update_mesh_vertices(id, positions, normals, count);
}
void Renderer::update_mesh_geometry(MeshId id,
                                    const float* positions,
                                    uint32_t vertex_count,
                                    const uint32_t* indices,
                                    uint32_t active_triangle_count,
                                    const float* normals,
                                    bool topology_changed) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->update_mesh_geometry(id, positions, vertex_count, indices, active_triangle_count, normals, topology_changed);
}
void Renderer::remove_mesh(MeshId id) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->remove_mesh(id);
}
InstanceId Renderer::add_instance(MeshId mesh_id, const std::array<float, 16>& model_col_major, bool visible) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  return scene_->add_instance(mesh_id, model_col_major, visible);
}
void Renderer::set_instance_transforms(const std::vector<InstanceId>& handles,
                                       const std::vector<std::array<float, 16>>& matrices_col_major) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->set_instance_transforms(handles, matrices_col_major);
}
void Renderer::set_instance_visible(InstanceId id, bool visible) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->set_instance_visible(id, visible);
}
void Renderer::remove_instance(InstanceId id) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->remove_instance(id);
}
void Renderer::set_lights(const std::vector<LightSpec>& lights) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->set_lights(lights);
}
void Renderer::set_environment(const EnvironmentSpec& env) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->set_environment(env);
}
void Renderer::set_tonemap(const TonemapSpec& tm) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  scene_->set_tonemap(tm);
}
void Renderer::clear_scene() {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  cancel_pending_locked(/*noexcept_mode=*/false);
  ring_->wait_all();
  scene_->clear_scene();
  // Release per-camera slots & DLSS-RR temporal handles so a new scene in a resident
  // Renderer starts with bit-exact identical state to a fresh process and leaks zero VRAM.
  camera_slots_.clear();
}

void Renderer::cancel_pending_locked(bool noexcept_mode) {
  if (!pending_ticket_) return;
  const uint64_t tv = pending_ticket_->timeline_value;
  if (ring_) {
    if (noexcept_mode) ring_->wait_all_noexcept();
    else if (tv > 0) ring_->wait(tv);
  }
  if (scene_ && tv > 0) {
    try {
      scene_->collect_garbage(tv);
    } catch (...) {
      if (!noexcept_mode) {
        pending_ticket_.reset();
        throw;
      }
    }
  }
  pending_ticket_.reset();
}

void Renderer::cancel_pending() {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  cancel_pending_locked(/*noexcept_mode=*/false);
}

bool Renderer::has_pending_ticket() const {
  std::lock_guard<std::mutex> lock(api_mutex_);
  return pending_ticket_ != nullptr;
}

// ---------------------------------------------------------------------------
// Output buffers & Probe pipelines
// ---------------------------------------------------------------------------
void Renderer::destroy_probe_pipelines(ProbePipelines& p) noexcept {
  if (!rt_) return;
  VkDevice dev = rt_->device();
  const auto& vk = rt_->vk();
  if (p.desc_pool != VK_NULL_HANDLE) {
    vk.vkDestroyDescriptorPool(dev, p.desc_pool, nullptr);
    p.desc_pool = VK_NULL_HANDLE;
  }
  p.desc_sets.clear();
  if (p.synth_pipeline != VK_NULL_HANDLE) {
    vk.vkDestroyPipeline(dev, p.synth_pipeline, nullptr);
    p.synth_pipeline = VK_NULL_HANDLE;
  }
  if (p.pack_pipeline != VK_NULL_HANDLE) {
    vk.vkDestroyPipeline(dev, p.pack_pipeline, nullptr);
    p.pack_pipeline = VK_NULL_HANDLE;
  }
  if (p.layout != VK_NULL_HANDLE) {
    vk.vkDestroyPipelineLayout(dev, p.layout, nullptr);
    p.layout = VK_NULL_HANDLE;
  }
  if (p.dsl != VK_NULL_HANDLE) {
    vk.vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr);
    p.dsl = VK_NULL_HANDLE;
  }
}

void Renderer::ensure_probe_pipelines(uint32_t view_count) {
  VkDevice dev = rt_->device();
  const auto& vk = rt_->vk();

  if (probe_.synth_pipeline == VK_NULL_HANDLE || probe_.pack_pipeline == VK_NULL_HANDLE) {
    ProbePipelines tmp{};
    try {
      VkDescriptorSetLayoutBinding bindings[9]{};
      for (uint32_t i = 0; i < 8; ++i) {
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
      }
      bindings[8] = {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

      VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
      dsl_ci.bindingCount = 9;
      dsl_ci.pBindings = bindings;
      SIMOPTICA_VK_CHECK(vk.vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &tmp.dsl));

      VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ProbePushConstants)};
      VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
      pl_ci.setLayoutCount = 1;
      pl_ci.pSetLayouts = &tmp.dsl;
      pl_ci.pushConstantRangeCount = 1;
      pl_ci.pPushConstantRanges = &pcr;
      SIMOPTICA_VK_CHECK(vk.vkCreatePipelineLayout(dev, &pl_ci, nullptr, &tmp.layout));

      auto spv_synth = rt_->slang().compile_spirv(
          {"m0_probe.slang", "synthesize_guides", {}, effective_shader_dir_});
      auto spv_pack = rt_->slang().compile_spirv(
          {"m0_probe.slang", "pack_rgb8", {}, effective_shader_dir_});

      tmp.synth_pipeline = create_compute_pipeline(*rt_, tmp.layout, spv_synth);
      tmp.pack_pipeline = create_compute_pipeline(*rt_, tmp.layout, spv_pack);
    } catch (...) {
      destroy_probe_pipelines(tmp);
      throw;
    }
    destroy_probe_pipelines(probe_);
    probe_ = std::move(tmp);
  }

  if (probe_.desc_sets.size() < view_count) {
    ring_->wait_all();
    const uint32_t alloc_count = std::max(view_count, 4u);
    VkDescriptorPoolSize sizes[2]{
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, alloc_count * 8u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, alloc_count},
    };
    VkDescriptorPool new_pool = VK_NULL_HANDLE;
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = alloc_count;
    pool_ci.poolSizeCount = 2;
    pool_ci.pPoolSizes = sizes;
    SIMOPTICA_VK_CHECK(vk.vkCreateDescriptorPool(dev, &pool_ci, nullptr, &new_pool));

    std::vector<VkDescriptorSet> new_sets(alloc_count, VK_NULL_HANDLE);
    std::vector<VkDescriptorSetLayout> layouts(alloc_count, probe_.dsl);
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = new_pool;
    ai.descriptorSetCount = alloc_count;
    ai.pSetLayouts = layouts.data();
    VkResult res = vk.vkAllocateDescriptorSets(dev, &ai, new_sets.data());
    if (res != VK_SUCCESS) {
      vk.vkDestroyDescriptorPool(dev, new_pool, nullptr);
      SIMOPTICA_VK_CHECK(res);
    }
    if (probe_.desc_pool != VK_NULL_HANDLE) vk.vkDestroyDescriptorPool(dev, probe_.desc_pool, nullptr);
    probe_.desc_pool = new_pool;
    probe_.desc_sets = std::move(new_sets);
  }
}

void Renderer::ensure_output_buffers(uint32_t view_count, uint32_t width, uint32_t height) {
  // Pad device storage buffer to 12-byte (4-pixel) multiple so non-multiple-of-4 resolutions never overrun (Codex M1 #15)
  const uint64_t total_px = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
  const VkDeviceSize logical_bytes = static_cast<VkDeviceSize>(total_px * 3ull);
  const VkDeviceSize padded_bytes = static_cast<VkDeviceSize>(((total_px + 3ull) / 4ull) * 12ull);
  const VkBufferUsageFlags dev_usage =
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  const bool use_cuda = config_.enable_cuda_interop && rt_->has_cuda_interop();

  if (output_view_count_ == view_count && output_width_ == width && output_height_ == height) {
    if (use_cuda) {
      for (uint32_t k = 0; k < view_count; ++k) {
        if (!output_rgb_cuda_[k] || output_rgb_cuda_[k].use_count() > 1) {
          output_rgb_cuda_[k] = std::make_shared<rhi::CudaExportBuffer>(rt_, padded_bytes, dev_usage);
        }
      }
    }
    return;
  }

  ring_->wait_all();
  std::vector<std::shared_ptr<rhi::CudaExportBuffer>> new_cuda;
  std::vector<rhi::Buffer> new_vma;
  std::vector<rhi::Buffer> new_staging;

  if (use_cuda) {
    new_cuda.reserve(view_count);
    for (uint32_t i = 0; i < view_count; ++i) {
      new_cuda.push_back(std::make_shared<rhi::CudaExportBuffer>(rt_, padded_bytes, dev_usage));
    }
  } else {
    new_vma.reserve(view_count);
    for (uint32_t i = 0; i < view_count; ++i) {
      new_vma.emplace_back(*rt_, padded_bytes, dev_usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    }
  }
  new_staging.reserve(view_count);
  for (uint32_t i = 0; i < view_count; ++i) {
    new_staging.emplace_back(
        *rt_, logical_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
  }

  output_rgb_cuda_ = std::move(new_cuda);
  output_rgb_vma_ = std::move(new_vma);
  staging_rgb_ = std::move(new_staging);
  output_view_count_ = view_count;
  output_width_ = width;
  output_height_ = height;
}

// ---------------------------------------------------------------------------
// M1/M2: Full 5-Pass PBR multi-view rendering (sync, zero-copy into, & async tickets)
// ---------------------------------------------------------------------------
RenderBatchResult Renderer::render_views(const std::vector<CameraSpec>& views,
                                         const RenderBudget& budget,
                                         const std::vector<std::string>& aovs) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  RenderTicket ticket = submit_views_locked(views, budget, aovs);

  RenderBatchResult result;
  result.widths = ticket.widths;
  result.heights = ticket.heights;
  result.rgb_images.resize(views.size());
  std::vector<uint8_t*> ptrs(views.size(), nullptr);
  std::vector<size_t> byte_sizes(views.size(), 0);
  try {
    for (size_t i = 0; i < views.size(); ++i) {
      const size_t bytes =
          static_cast<size_t>(views[i].width) * static_cast<size_t>(views[i].height) * 3u;
      result.rgb_images[i].resize(bytes);
      ptrs[i] = result.rgb_images[i].data();
      byte_sizes[i] = bytes;
    }
    CollectBatchResult collected = collect_into_locked(ticket, ptrs, byte_sizes, /*timeout_ms=*/-1);
    result.aovs = std::move(collected.aovs);
    result.timing = collected.timing;
    result.timeline_value = collected.timeline_value;
    return result;
  } catch (...) {
    cancel_pending_locked(/*noexcept_mode=*/true);
    throw;
  }
}

CollectBatchResult Renderer::render_views_into(const std::vector<CameraSpec>& views,
                                               const std::vector<uint8_t*>& out_rgb_ptrs,
                                               const std::vector<size_t>& out_rgb_byte_sizes,
                                               const RenderBudget& budget,
                                               const std::vector<std::string>& aovs) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  if (out_rgb_ptrs.size() != views.size() || out_rgb_byte_sizes.size() != views.size()) {
    throw std::invalid_argument("render_views_into: out_rgb_ptrs length must match views length.");
  }
  for (size_t i = 0; i < out_rgb_ptrs.size(); ++i) {
    if (!out_rgb_ptrs[i]) {
      throw std::invalid_argument("render_views_into: null output buffer at index " + std::to_string(i));
    }
    const size_t req = static_cast<size_t>(views[i].width) * static_cast<size_t>(views[i].height) * 3u;
    if (out_rgb_byte_sizes[i] < req) {
      throw std::invalid_argument("render_views_into: output buffer too small at index " + std::to_string(i));
    }
  }
  RenderTicket ticket = submit_views_locked(views, budget, aovs);
  try {
    return collect_into_locked(ticket, out_rgb_ptrs, out_rgb_byte_sizes, /*timeout_ms=*/-1);
  } catch (...) {
    cancel_pending_locked(/*noexcept_mode=*/true);
    throw;
  }
}

RenderTicket Renderer::submit_views(const std::vector<CameraSpec>& views,
                                    const RenderBudget& budget,
                                    const std::vector<std::string>& aovs) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  return submit_views_locked(views, budget, aovs);
}

CollectBatchResult Renderer::collect_into(RenderTicket& ticket,
                                          const std::vector<uint8_t*>& out_rgb_ptrs,
                                          const std::vector<size_t>& out_rgb_byte_sizes,
                                          int64_t timeout_ms) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  return collect_into_locked(ticket, out_rgb_ptrs, out_rgb_byte_sizes, timeout_ms);
}

RenderTicket Renderer::submit_views_locked(const std::vector<CameraSpec>& views,
                                           const RenderBudget& budget,
                                           const std::vector<std::string>& aovs) {
  if (pending_ticket_) {
    throw std::runtime_error(
        "Renderer has an uncollected async RenderTicket; call collect_into() or cancel_pending() first.");
  }
  if (views.empty()) {
    throw std::invalid_argument("render_views: views must not be empty.");
  }
  const uint32_t preflight_max_si =
      std::max(budget.max_surface_index, scene_->max_material_surface_index());
  if (budget.max_surface_index == 0 || preflight_max_si > kMaxSupportedSurfaceIndex) {
    throw std::invalid_argument(
        "render_views: effective max_surface_index must be in [1, 64] (got " +
        std::to_string(preflight_max_si) + ").");
  }

  // Preflight validate all views, camera calibration, buffer ranges & dispatch limits BEFORE touching GPU state
  std::unordered_set<std::string> seen_ids;
  const auto& lim = rt_->limits();
  for (const auto& v : views) {
    if (v.camera_id.empty()) {
      throw std::invalid_argument("render_views: camera_id must not be empty.");
    }
    if (!seen_ids.insert(v.camera_id).second) {
      throw std::invalid_argument("render_views: duplicate camera_id: " + v.camera_id);
    }
    if (v.width == 0 || v.height == 0 || v.width > lim.maxImageDimension2D ||
        v.height > lim.maxImageDimension2D) {
      throw std::invalid_argument("render_views: invalid view dimensions.");
    }
    if (!std::isfinite(v.fx) || !std::isfinite(v.fy) || v.fx <= 0.0f || v.fy <= 0.0f ||
        !std::isfinite(v.cx) || !std::isfinite(v.cy) || !std::isfinite(v.skew) ||
        !std::isfinite(v.near_plane) || !std::isfinite(v.far_plane) ||
        v.near_plane <= 0.0f || v.far_plane <= v.near_plane) {
      throw std::invalid_argument("render_views: invalid camera intrinsics or clip planes for " + v.camera_id);
    }
    if (!is_valid_camera_pose(v.world_from_camera)) {
      throw std::invalid_argument("render_views: non-finite or singular camera pose for " + v.camera_id);
    }
    const uint64_t px = static_cast<uint64_t>(v.width) * static_cast<uint64_t>(v.height);
    const uint64_t padded_rgb_bytes = ((px + 3ull) / 4ull) * 12ull;
    const uint64_t compact_bytes = px * 20ull;
    const uint64_t exc_bytes = (px + 1ull) * 4ull;
    if (padded_rgb_bytes > lim.maxStorageBufferRange || compact_bytes > lim.maxStorageBufferRange ||
        exc_bytes > lim.maxStorageBufferRange) {
      throw std::invalid_argument("render_views: view resolution exceeds device maxStorageBufferRange.");
    }
    const uint64_t gx = (static_cast<uint64_t>(v.width) + 15ull) / 16ull;
    const uint64_t gy = (static_cast<uint64_t>(v.height) + 15ull) / 16ull;
    const uint64_t exc_groups = (px + 63ull) / 64ull;
    const uint64_t pack_groups = (((px + 3ull) / 4ull) + 255ull) / 256ull;
    if (gx > lim.maxComputeWorkGroupCount[0] || gy > lim.maxComputeWorkGroupCount[1] ||
        exc_groups > lim.maxComputeWorkGroupCount[0] || pack_groups > lim.maxComputeWorkGroupCount[0]) {
      throw std::invalid_argument("render_views: view dispatch exceeds device maxComputeWorkGroupCount.");
    }
    if (!v.response_lut.empty() && v.response_lut.size() != 256u * 3u) {
      throw std::invalid_argument("render_views: response_lut must have length 768 (256x3 uint8).");
    }
  }

  for (const auto& aov : aovs) {
    if (aov != "hdr" && aov != "base_color" && aov != "diffuse_albedo" &&
        aov != "normal_roughness" && aov != "material" && aov != "irradiance" &&
        aov != "motion" && aov != "depth") {
      throw std::invalid_argument("render_views: unsupported AOV name: " + aov);
    }
  }

  // Preflight check DLSS requirement & max group size before any group submits
  const DenoiserMode requested_denoiser =
      (config_.denoiser == DenoiserMode::Off) ? DenoiserMode::Off : budget.denoiser;
  if (requested_denoiser == DenoiserMode::DlssRayReconstruction && !rt_->has_dlss_rr() && config_.require_dlss) {
    throw std::runtime_error("render_views: DLSS-RR required but unavailable.");
  }

  // Group views by (width, height) while preserving original output order (Spec 3 §4.2)
  std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> groups;
  uint32_t max_group_k = 1;
  for (uint32_t i = 0; i < views.size(); ++i) {
    auto& g = groups[{views[i].width, views[i].height}];
    g.push_back(i);
    max_group_k = std::max<uint32_t>(max_group_k, static_cast<uint32_t>(g.size()));
  }
  pbr_exec_->ensure_ready(max_group_k);

  auto batch = std::make_unique<PendingAsyncBatch>();
  batch->renderer_id = renderer_id_;
  batch->ticket_id = next_ticket_id_++;
  batch->view_count = static_cast<uint32_t>(views.size());
  batch->widths.resize(views.size());
  batch->heights.resize(views.size());
  for (size_t i = 0; i < views.size(); ++i) {
    batch->widths[i] = views[i].width;
    batch->heights[i] = views[i].height;
  }
  batch->aovs = aovs;
  batch->rgb_reads.reserve(views.size());
  batch->aov_reads.reserve(views.size() * aovs.size());
  batch->start_time = Clock::now();
  batch->timing.view_count = batch->view_count;

  // Reset mixed-resolution CUDA export map to exact original batch order (Codex M1 #9)
  last_batch_cuda_views_.assign(views.size(), CudaViewLease{});

  // Declared AFTER `batch` so ~BatchSubmitGuard() ALWAYS drains GPU before `batch` buffers destruct (Codex M2 P0-2)
  const bool is_multi_group = groups.size() > 1;
  bool stored_pending = false;
  struct BatchSubmitGuard {
    rhi::CommandRing* ring;
    scene::SceneManager* scene;
    bool* stored_flag;
    uint64_t* latest_tv;
    ~BatchSubmitGuard() noexcept {
      if (!*stored_flag && *latest_tv > 0 && ring) {
        ring->wait_all_noexcept();
        if (scene) {
          try {
            scene->collect_garbage(*latest_tv);
          } catch (...) {
          }
        }
      }
    }
  } batch_guard{ring_.get(), scene_.get(), &stored_pending, &batch->timeline_value};

  size_t group_idx = 0;
  for (const auto& [dim, idxs] : groups) {
    if (group_idx > 0) {
      // Wait for prior resolution group before rewriting shared scene_globals_ubo_
      ring_->wait_all();
    }
    std::vector<CameraSpec> group_views;
    group_views.reserve(idxs.size());
    for (uint32_t idx : idxs) group_views.push_back(views[idx]);
    submit_same_size_group_locked(group_views, idxs, budget, aovs, is_multi_group, *batch);
    ++group_idx;
  }

  batch->submit_time = Clock::now();

  RenderTicket ticket;
  ticket.renderer_id = batch->renderer_id;
  ticket.ticket_id = batch->ticket_id;
  ticket.timeline_value = batch->timeline_value;
  ticket.view_count = batch->view_count;
  ticket.widths = batch->widths;
  ticket.heights = batch->heights;
  ticket.aovs = batch->aovs;
  ticket.active = true;

  pending_ticket_ = std::move(batch);
  stored_pending = true;
  return ticket;
}

void Renderer::submit_same_size_group_locked(const std::vector<CameraSpec>& views,
                                             const std::vector<uint32_t>& out_indices,
                                             const RenderBudget& budget,
                                             const std::vector<std::string>& aovs,
                                             bool use_owned_staging,
                                             PendingAsyncBatch& batch) {
  const auto t_start = Clock::now();
  const uint32_t W = views[0].width;
  const uint32_t H = views[0].height;
  const uint32_t K = static_cast<uint32_t>(views.size());
  const uint64_t total_pixels = static_cast<uint64_t>(W) * static_cast<uint64_t>(H);
  const VkDeviceSize byte_size = static_cast<VkDeviceSize>(total_pixels * 3ull);

  DenoiserMode effective_mode =
      (config_.denoiser == DenoiserMode::Off) ? DenoiserMode::Off : budget.denoiser;
  if (effective_mode == DenoiserMode::DlssRayReconstruction && !rt_->has_dlss_rr()) {
    if (config_.require_dlss) {
      throw std::runtime_error("render_views: DLSS-RR required but unavailable.");
    }
    effective_mode = DenoiserMode::Off;
  }

  pbr_exec_->ensure_ready(K);
  ensure_output_buffers(K, W, H);

  if (!output_rgb_cuda_.empty()) {
    for (uint32_t k = 0; k < K; ++k) {
      if (output_rgb_cuda_[k]->released_to_external()) {
        output_rgb_cuda_[k]->wait_consumer_complete();
      }
    }
  }

  // Stage per-camera slots transactionally
  struct PendingView {
    std::string camera_id;
    CameraSpecKey spec_key;
    CameraSlot* active_slot = nullptr;
    std::unique_ptr<CameraSlot> staged_new_slot;
    StagedSlotLayouts layouts;
    bool reset_this_frame = false;
    glm::mat4 clip_from_world{1.0f};
    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
  };
  std::vector<PendingView> pending(K);

  bool waited_for_rebuild = false;
  for (uint32_t k = 0; k < K; ++k) {
    auto& pv = pending[k];
    pv.camera_id = views[k].camera_id;
    pv.spec_key = CameraSpecKey::from_spec(views[k]);

    auto it = camera_slots_.find(pv.camera_id);
    CameraSlot* existing = (it != camera_slots_.end()) ? it->second.get() : nullptr;

    const bool need_rebuild =
        (!existing) ||
        (existing->spec_key.width != W || existing->spec_key.height != H) ||
        (!existing->denoiser || existing->denoiser->mode() != effective_mode) ||
        (!existing->visibility.valid()) ||
        (!existing->compact_material.valid());

    if (need_rebuild) {
      if (!waited_for_rebuild) {
        ring_->wait_all();
        waited_for_rebuild = true;
      }
      auto ns = std::make_unique<CameraSlot>();
      ns->spec_key = pv.spec_key;
      const VkImageUsageFlags hdr_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      const VkImageUsageFlags guide_usage =
          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      ns->color_hdr = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, hdr_usage);
      ns->denoised_hdr = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, hdr_usage);
      ns->diffuse_albedo = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, guide_usage);
      ns->specular_albedo = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, guide_usage);
      ns->normal_roughness = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, guide_usage);
      ns->depth = rhi::Image2D(*rt_, W, H, VK_FORMAT_R32_SFLOAT, guide_usage);
      ns->motion_vectors = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16_SFLOAT, guide_usage);
      ns->specular_hit_dist = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16_SFLOAT, guide_usage);
      ns->visibility = rhi::Image2D(*rt_, W, H, VK_FORMAT_R32G32_UINT, guide_usage);
      ns->aov_material = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, guide_usage);
      ns->aov_irradiance = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, guide_usage);
      ns->aov_base_color = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, guide_usage);

      ns->compact_material = rhi::Buffer(
          *rt_, static_cast<VkDeviceSize>(total_pixels * 20ull),
          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
      ns->exception_queue = rhi::Buffer(
          *rt_, static_cast<VkDeviceSize>((total_pixels + 1ull) * sizeof(uint32_t)),
          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
      ns->indirect_dispatch = rhi::Buffer(
          *rt_, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
          VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
      ns->cam_ubo = rhi::Buffer(
          *rt_, sizeof(GpuCameraView), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
          VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
          VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
      ns->tonemap_ubo = rhi::Buffer(
          *rt_, sizeof(GpuTonemapParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
          VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
          VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
      ns->response_lut_buf = rhi::Buffer(
          *rt_, 256u * 3u * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
          VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
          VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);

      if (effective_mode == DenoiserMode::DlssRayReconstruction) {
        ns->denoiser = std::make_unique<rhi::DlssRrDenoiser>(*rt_);
      } else {
        ns->denoiser = std::make_unique<rhi::PassthroughDenoiser>(*rt_);
      }
      ns->needs_reset = true;
      ns->history_frames = 0;
      pv.active_slot = ns.get();
      pv.staged_new_slot = std::move(ns);
      pv.reset_this_frame = true;
    } else {
      pv.active_slot = existing;
      pv.layouts.color_hdr = existing->color_hdr.layout();
      pv.layouts.denoised_hdr = existing->denoised_hdr.layout();
      pv.layouts.diffuse_albedo = existing->diffuse_albedo.layout();
      pv.layouts.specular_albedo = existing->specular_albedo.layout();
      pv.layouts.normal_roughness = existing->normal_roughness.layout();
      pv.layouts.depth = existing->depth.layout();
      pv.layouts.motion_vectors = existing->motion_vectors.layout();
      pv.layouts.specular_hit_dist = existing->specular_hit_dist.layout();
      pv.layouts.visibility = existing->visibility.layout();
      pv.layouts.aov_material = existing->aov_material.layout();
      pv.layouts.aov_irradiance = existing->aov_irradiance.layout();
      pv.layouts.aov_base_color = existing->aov_base_color.layout();
      const bool intrinsics_changed = !(existing->spec_key == pv.spec_key);
      pv.reset_this_frame = existing->needs_reset || views[k].reset_history || intrinsics_changed;
    }
  }

  auto slot_rec = ring_->begin_slot();
  VkCommandBuffer cmd = slot_rec.cmd;
  const auto& vk = rt_->vk();
  const auto t_prep = Clock::now();
  const auto t_pre_start = Clock::now();

  bool committed = false;
  bool handed_off = false;
  double ngx_cpu_ms = 0.0;
  scene::SyncTransaction sync_tx{};

  // Declared BEFORE drain_guard so GPU ALWAYS drains before submitted staging buffers destruct (Codex M2 P0-2)
  std::vector<PendingRgbStaging> group_rgb_reads;
  std::vector<PendingAovRead> group_aov_reads;
  group_rgb_reads.reserve(K);
  group_aov_reads.reserve(static_cast<size_t>(K) * aovs.size());

  // RAII guard ensures GPU work completes before any submitted staging/slot buffers unwind (Codex M1 #2, M2 P0-2)
  struct PostCommitDrainGuard {
    rhi::CommandRing* ring;
    bool* committed_flag;
    bool* handed_off_flag;
    ~PostCommitDrainGuard() noexcept {
      if (*committed_flag && !*handed_off_flag && ring) {
        ring->wait_all_noexcept();
      }
    }
  } drain_guard{ring_.get(), &committed, &handed_off};

  try {
    // Pass 0: Transactional SceneSync (uploads dirty meshes/textures/materials/lights + BLAS + TLAS)
    sync_tx = scene_->sync_to_gpu(cmd, slot_rec.next_timeline_value);

    const uint32_t effective_max_si =
        std::max(budget.max_surface_index, scene_->max_material_surface_index());
    if (effective_max_si > kMaxSupportedSurfaceIndex) {
      throw std::runtime_error("render_views: effective max_surface_index exceeds supported limit (64).");
    }

    // Populate SceneGlobals UBO
    GpuSceneGlobals globals{};
    const auto& env = scene_->environment();
    for (int c = 0; c < 3; ++c) {
      globals.ambient_color[c] = env.ambient_color[c];
      globals.sky_zenith[c] = env.sky_zenith[c];
      globals.sky_horizon[c] = env.sky_horizon[c];
      globals.sky_ground[c] = env.sky_ground[c];
    }
    globals.ambient_intensity = env.ambient_intensity;
    globals.env_enabled = env.enabled ? 1u : 0u;
    globals.light_count = scene_->active_light_count();
    globals.max_surface_index = effective_max_si;
    globals.instance_count = scene_->active_instance_count();
    globals.material_count = scene_->active_material_count();
    globals.direct_samples = std::max(1u, budget.direct_samples);
    globals.indirect_samples = budget.indirect_samples;
    globals.seed_salt = budget.seed_salt;
    globals.max_diffuse_bounces =
        (budget.max_diffuse_bounces == 0u) ? 0u : std::min(budget.max_diffuse_bounces, effective_max_si);
    std::memcpy(scene_globals_ubo_.mapped(), &globals, sizeof(globals));
    scene_globals_ubo_.flush();

    pbr_exec_->update_scene_descriptors(*scene_, scene_globals_ubo_);

    // Snapshot current instances for per-camera motion vector prev transforms + topology check
    auto curr_motion_keys = scene_->current_instance_motion_keys();
    const uint32_t n_inst = std::max<uint32_t>(1u, static_cast<uint32_t>(curr_motion_keys.size()));

    // Compute white balance 3x3 matrix once for this batch
    const auto& tm = scene_->tonemap();
    float wb[3][3]{};
    compute_white_balance_matrix(tm.temperature, tm.tint, wb);
    float linear_exposure = tm.exposure_is_ev ? std::exp2(tm.exposure) : tm.exposure;

    for (uint32_t k = 0; k < K; ++k) {
      CameraSlot& cs = *pending[k].active_slot;
      if (pending[k].staged_new_slot) {
        cs.denoiser->ensure_size(cmd, W, H, /*use_hw_depth=*/false);
      }

      // Per-camera inst_prev SSBO with topology_revision invalidation
      if (!cs.inst_prev_ssbo.valid() || cs.inst_prev_capacity < n_inst) {
        cs.inst_prev_ssbo = rhi::Buffer(
            *rt_, static_cast<VkDeviceSize>(n_inst) * sizeof(GpuInstancePrev),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
        cs.inst_prev_capacity = n_inst;
      }
      auto* prev_ptr = static_cast<GpuInstancePrev*>(cs.inst_prev_ssbo.mapped());
      if (curr_motion_keys.empty()) {
        std::memset(prev_ptr, 0, sizeof(GpuInstancePrev));
      } else {
        for (size_t i = 0; i < curr_motion_keys.size(); ++i) {
          const auto& mk = curr_motion_keys[i];
          GpuInstancePrev ip{};
          auto mit = cs.prev_instance_models.find(mk.instance_raw);
          auto tit = cs.prev_mesh_topology_rev.find(mk.mesh_slot);
          auto vit = cs.prev_mesh_vertex_rev.find(mk.mesh_slot);
          const bool topo_ok =
              (tit != cs.prev_mesh_topology_rev.end() && tit->second == mk.topology_revision);
          const bool base_valid = (!pending[k].reset_this_frame) && cs.has_prev_camera &&
                                  (mit != cs.prev_instance_models.end()) && topo_ok &&
                                  (vit != cs.prev_mesh_vertex_rev.end());
          if (base_valid && vit->second == mk.vertex_revision) {
            // Static or rigid-only motion since this camera's previous frame (zero ghost refit delta, Codex M1 #7)
            std::memcpy(ip.prev_model, mit->second.data(), sizeof(ip.prev_model));
            ip.valid_motion = 1u;
            ip.has_prev_verts = 0u;
          } else if (base_valid && vit->second + 1ull == mk.vertex_revision && mk.has_prev_verts) {
            // Exact single-step vertex deformation since this camera's previous frame
            std::memcpy(ip.prev_model, mit->second.data(), sizeof(ip.prev_model));
            ip.valid_motion = 1u;
            ip.has_prev_verts = 1u;
          } else {
            // New instance, topology change, or multi-step deformation -> invalidate motion cleanly
            std::memcpy(ip.prev_model, mk.model.data(), sizeof(ip.prev_model));
            ip.valid_motion = 0u;
            ip.has_prev_verts = 0u;
          }
          prev_ptr[i] = ip;
        }
      }
      cs.inst_prev_ssbo.flush();

      // Camera UBO
      glm::mat4 wfc;
      std::memcpy(glm::value_ptr(wfc), views[k].world_from_camera.data(), sizeof(float) * 16);
      glm::mat4 cfw = glm::inverse(wfc);
      glm::mat4 proj = build_pinhole_projection(views[k]);
      glm::mat4 clip_from_world = proj * cfw;
      pending[k].clip_from_world = clip_from_world;

      float jx = 0.0f, jy = 0.0f;
      if (budget.enable_jitter && effective_mode == DenoiserMode::DlssRayReconstruction) {
        uint32_t j_idx = static_cast<uint32_t>((cs.history_frames % 16u) + 1u);
        jx = halton(j_idx, 2) - 0.5f;
        jy = halton(j_idx, 3) - 0.5f;
      }
      pending[k].jitter_x = jx;
      pending[k].jitter_y = jy;

      GpuCameraView gcam{};
      std::memcpy(gcam.world_from_camera, glm::value_ptr(wfc), sizeof(float) * 16);
      std::memcpy(gcam.camera_from_world, glm::value_ptr(cfw), sizeof(float) * 16);
      std::memcpy(gcam.clip_from_world, glm::value_ptr(clip_from_world), sizeof(float) * 16);
      if (cs.has_prev_camera && !pending[k].reset_this_frame) {
        std::memcpy(gcam.prev_clip_from_world, cs.prev_clip_from_world.data(), sizeof(float) * 16);
      } else {
        std::memcpy(gcam.prev_clip_from_world, glm::value_ptr(clip_from_world), sizeof(float) * 16);
      }
      gcam.width = W;
      gcam.height = H;
      // Stable per-camera seed key so multi-view batching matches standalone single-camera renders bit-for-bit
      gcam.view_index = fnv1a_32(views[k].camera_id);
      // Deterministic per-camera frame index so reset_history() reproduces exact RNG state (Codex M1 #30)
      gcam.frame_index = pending[k].reset_this_frame ? 0u : static_cast<uint32_t>(cs.history_frames);
      gcam.fx = views[k].fx;
      gcam.fy = views[k].fy;
      gcam.cx = views[k].cx;
      gcam.cy = views[k].cy;
      gcam.skew = views[k].skew;
      gcam.near_plane = views[k].near_plane;
      gcam.far_plane = views[k].far_plane;
      gcam.jitter_x = jx;
      gcam.jitter_y = jy;
      gcam.has_response_lut = views[k].response_lut.empty() ? 0u : 1u;
      std::memcpy(cs.cam_ubo.mapped(), &gcam, sizeof(gcam));
      cs.cam_ubo.flush();

      // Per-camera response LUT upload (256x3 uint8 -> 768 uint32)
      auto* lut_dst = static_cast<uint32_t*>(cs.response_lut_buf.mapped());
      if (!views[k].response_lut.empty()) {
        for (size_t i = 0; i < 256u * 3u; ++i) lut_dst[i] = views[k].response_lut[i];
      } else {
        for (uint32_t i = 0; i < 256u; ++i) {
          lut_dst[i * 3 + 0] = i;
          lut_dst[i * 3 + 1] = i;
          lut_dst[i * 3 + 2] = i;
        }
      }
      cs.response_lut_buf.flush();

      // Tonemap UBO
      GpuTonemapParams gtm{};
      gtm.wb_row0[0] = wb[0][0]; gtm.wb_row0[1] = wb[0][1]; gtm.wb_row0[2] = wb[0][2]; gtm.wb_row0[3] = linear_exposure;
      gtm.wb_row1[0] = wb[1][0]; gtm.wb_row1[1] = wb[1][1]; gtm.wb_row1[2] = wb[1][2]; gtm.wb_row1[3] = tm.brightness;
      gtm.wb_row2[0] = wb[2][0]; gtm.wb_row2[1] = wb[2][1]; gtm.wb_row2[2] = wb[2][2]; gtm.wb_row2[3] = tm.contrast;
      gtm.saturation = tm.saturation;
      gtm.vignette = tm.vignette;
      gtm.method = static_cast<uint32_t>(tm.method);
      gtm.active = tm.active ? 1u : 0u;
      gtm.width = W;
      gtm.height = H;
      gtm.has_response_lut = views[k].response_lut.empty() ? 0u : 1u;
      std::memcpy(cs.tonemap_ubo.mapped(), &gtm, sizeof(gtm));
      cs.tonemap_ubo.flush();

      VkBuffer out_buf = !output_rgb_cuda_.empty() ? output_rgb_cuda_[k]->vk_buffer()
                                                   : output_rgb_vma_[k].handle();
      pipeline::ViewBindings vb{};
      vb.cam_ubo = &cs.cam_ubo;
      vb.inst_prev_ssbo = &cs.inst_prev_ssbo;
      vb.radiance_hdr = &cs.color_hdr;
      vb.denoised_hdr = &cs.denoised_hdr;
      vb.diffuse_albedo = &cs.diffuse_albedo;
      vb.specular_albedo = &cs.specular_albedo;
      vb.normal_roughness = &cs.normal_roughness;
      vb.depth = &cs.depth;
      vb.motion_vectors = &cs.motion_vectors;
      vb.specular_hit_dist = &cs.specular_hit_dist;
      vb.visibility = &cs.visibility;
      vb.compact_material = &cs.compact_material;
      vb.exception_queue = &cs.exception_queue;
      vb.aov_material = &cs.aov_material;
      vb.aov_irradiance = &cs.aov_irradiance;
      vb.aov_base_color = &cs.aov_base_color;
      vb.output_rgb8 = out_buf;
      vb.response_lut = &cs.response_lut_buf;
      vb.tonemap_ubo = &cs.tonemap_ubo;
      vb.indirect_dispatch = &cs.indirect_dispatch;
      pbr_exec_->update_view_descriptors(k, vb);

      // Zero exception_queue[0] atomic counter
      vk.vkCmdFillBuffer(cmd, cs.exception_queue.handle(), 0, 4, 0u);
      VkBufferMemoryBarrier2 qzero{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
      qzero.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
      qzero.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      qzero.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      qzero.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
      qzero.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      qzero.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      qzero.buffer = cs.exception_queue.handle();
      qzero.offset = 0;
      qzero.size = 4;
      VkDependencyInfo qdep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      qdep.bufferMemoryBarrierCount = 1;
      qdep.pBufferMemoryBarriers = &qzero;
      vk.vkCmdPipelineBarrier2(cmd, &qdep);

      // Transition all writable images into GENERAL
      auto& lay = pending[k].layouts;
      auto to_gen = [&](const rhi::Image2D& img, VkImageLayout& tracked) {
        img.transition_staged(cmd, tracked,
                              VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                              VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                                  VK_ACCESS_2_TRANSFER_READ_BIT,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                              VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT);
      };
      to_gen(cs.color_hdr, lay.color_hdr);
      to_gen(cs.diffuse_albedo, lay.diffuse_albedo);
      to_gen(cs.specular_albedo, lay.specular_albedo);
      to_gen(cs.normal_roughness, lay.normal_roughness);
      to_gen(cs.depth, lay.depth);
      to_gen(cs.motion_vectors, lay.motion_vectors);
      to_gen(cs.specular_hit_dist, lay.specular_hit_dist);
      to_gen(cs.visibility, lay.visibility);
      to_gen(cs.aov_material, lay.aov_material);
      to_gen(cs.aov_irradiance, lay.aov_irradiance);
      to_gen(cs.aov_base_color, lay.aov_base_color);

      // Pass 1: PrimaryGBuffer + Guides + CompactMaterial + ExceptionQueue
      pbr_exec_->record_pass_primary(cmd, k, W, H);
    }

    // Barrier Pass 1 -> Pass 2
    auto compute_rw_barrier = [&]() {
      VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
      VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      dep.memoryBarrierCount = 1;
      dep.pMemoryBarriers = &mb;
      vk.vkCmdPipelineBarrier2(cmd, &dep);
    };
    compute_rw_barrier();

    // Pass 2: DirectLighting for all K views
    for (uint32_t k = 0; k < K; ++k) {
      pbr_exec_->record_pass_direct(cmd, k, W, H);
    }
    compute_rw_barrier();

    // Pass 3: IndirectGI + ExceptionFullTrace (Compute RayQuery default, or RT Pipeline A/B)
    const bool use_rt_indirect = budget.use_rt_pipeline_indirect && rt_->has_ray_tracing_pipeline();
    if (use_rt_indirect) {
      // Ensure Pass 2 Compute writes are visible to Ray Tracing shader stage
      VkMemoryBarrier2 to_rt{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      to_rt.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
      to_rt.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
      to_rt.dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
      to_rt.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
      VkDependencyInfo dep_rt{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      dep_rt.memoryBarrierCount = 1;
      dep_rt.pMemoryBarriers = &to_rt;
      vk.vkCmdPipelineBarrier2(cmd, &dep_rt);

      for (uint32_t k = 0; k < K; ++k) {
        pbr_exec_->record_pass_indirect_rt(cmd, k, W, H);
      }

      // Synchronize RT shader writes back to Compute / Copy for Pass 4 Denoise & AOV readback
      VkMemoryBarrier2 from_rt{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      from_rt.srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
      from_rt.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
      from_rt.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
      from_rt.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                              VK_ACCESS_2_TRANSFER_READ_BIT;
      VkDependencyInfo dep_back{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      dep_back.memoryBarrierCount = 1;
      dep_back.pMemoryBarriers = &from_rt;
      vk.vkCmdPipelineBarrier2(cmd, &dep_back);
    } else {
      for (uint32_t k = 0; k < K; ++k) {
        pbr_exec_->record_pass_indirect(cmd, k, W, H, pending[k].active_slot->indirect_dispatch.handle());
      }
    }

    const auto t_ngx_start = Clock::now();

    // Pass 4: Denoise (DLSS-RR or Passthrough) for all K views
    for (uint32_t k = 0; k < K; ++k) {
      CameraSlot& cs = *pending[k].active_slot;
      auto& lay = pending[k].layouts;
      glm::mat4 wfc;
      std::memcpy(glm::value_ptr(wfc), views[k].world_from_camera.data(), sizeof(float) * 16);
      glm::mat4 cfw = glm::inverse(wfc);
      glm::mat4 proj = build_pinhole_projection(views[k]);

      rhi::DenoiserInputs di{};
      di.color_hdr = &cs.color_hdr;
      di.output_hdr = &cs.denoised_hdr;
      di.diffuse_albedo = &cs.diffuse_albedo;
      di.specular_albedo = &cs.specular_albedo;
      di.normal_roughness = &cs.normal_roughness;
      di.depth = &cs.depth;
      di.motion_vectors = &cs.motion_vectors;
      di.specular_hit_dist = &cs.specular_hit_dist;
      di.color_layout = &lay.color_hdr;
      di.output_layout = &lay.denoised_hdr;
      di.diffuse_layout = &lay.diffuse_albedo;
      di.specular_layout = &lay.specular_albedo;
      di.normal_rough_layout = &lay.normal_roughness;
      di.depth_layout = &lay.depth;
      di.motion_layout = &lay.motion_vectors;
      di.spec_hit_layout = &lay.specular_hit_dist;
      di.width = W;
      di.height = H;
      di.jitter_x = pending[k].jitter_x;
      di.jitter_y = pending[k].jitter_y;
      di.reset_history = pending[k].reset_this_frame;
      di.use_hw_depth = false;
      std::memcpy(di.world_to_view.data(), glm::value_ptr(cfw), sizeof(float) * 16);
      std::memcpy(di.view_to_clip.data(), glm::value_ptr(proj), sizeof(float) * 16);
      cs.denoiser->evaluate(cmd, di);
    }
    const auto t_ngx_end = Clock::now();
    ngx_cpu_ms = elapsed_ms(t_ngx_start, t_ngx_end);

    // Pass 5: PostAndOutput (WB/Tonemap/GPU LUT/aligned RGB8 pack + DMA + optional AOV readback)
    for (uint32_t k = 0; k < K; ++k) {
      VkBuffer out_buf = !output_rgb_cuda_.empty() ? output_rgb_cuda_[k]->vk_buffer()
                                                   : output_rgb_vma_[k].handle();
      PendingRgbStaging rgb_dst;
      rgb_dst.out_index = out_indices[k];
      rgb_dst.width = W;
      rgb_dst.height = H;
      rgb_dst.byte_size = byte_size;
      VkBuffer dst_staging_handle = VK_NULL_HANDLE;
      if (use_owned_staging) {
        rgb_dst.uses_shared_staging = false;
        rgb_dst.owned_staging = rhi::Buffer(
            *rt_, byte_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
        dst_staging_handle = rgb_dst.owned_staging.handle();
      } else {
        rgb_dst.uses_shared_staging = true;
        rgb_dst.shared_slot_k = k;
        dst_staging_handle = staging_rgb_[k].handle();
      }

      if (!output_rgb_cuda_.empty() && output_rgb_cuda_[k]->released_to_external()) {
        VkBufferMemoryBarrier2 acq{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        acq.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        acq.srcAccessMask = VK_ACCESS_2_NONE;
        acq.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        acq.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        acq.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        acq.dstQueueFamilyIndex = rt_->queue_family();
        acq.buffer = out_buf;
        acq.offset = 0;
        acq.size = byte_size;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.bufferMemoryBarrierCount = 1;
        dep.pBufferMemoryBarriers = &acq;
        vk.vkCmdPipelineBarrier2(cmd, &dep);
      }

      pbr_exec_->record_pass_post(cmd, k, W, H);

      VkBufferMemoryBarrier2 pre_copy[2]{};
      pre_copy[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
      pre_copy[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      pre_copy[0].srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
      pre_copy[0].dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
      pre_copy[0].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
      pre_copy[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre_copy[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre_copy[0].buffer = out_buf;
      pre_copy[0].offset = 0;
      pre_copy[0].size = byte_size;

      pre_copy[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
      pre_copy[1].srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
      pre_copy[1].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT;
      pre_copy[1].dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
      pre_copy[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      pre_copy[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre_copy[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre_copy[1].buffer = dst_staging_handle;
      pre_copy[1].offset = 0;
      pre_copy[1].size = byte_size;

      VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      dep.bufferMemoryBarrierCount = 2;
      dep.pBufferMemoryBarriers = pre_copy;
      vk.vkCmdPipelineBarrier2(cmd, &dep);

      VkBufferCopy2 region{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
      region.size = byte_size;
      VkCopyBufferInfo2 copy_info{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
      copy_info.srcBuffer = out_buf;
      copy_info.dstBuffer = dst_staging_handle;
      copy_info.regionCount = 1;
      copy_info.pRegions = &region;
      vk.vkCmdCopyBuffer2(cmd, &copy_info);

      VkBufferMemoryBarrier2 host_bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
      host_bmb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
      host_bmb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      host_bmb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      host_bmb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
      host_bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      host_bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      host_bmb.buffer = dst_staging_handle;
      host_bmb.offset = 0;
      host_bmb.size = byte_size;

      if (!output_rgb_cuda_.empty()) {
        VkBufferMemoryBarrier2 rel{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        rel.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        rel.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        rel.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
        rel.dstAccessMask = VK_ACCESS_2_NONE;
        rel.srcQueueFamilyIndex = rt_->queue_family();
        rel.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        rel.buffer = out_buf;
        rel.offset = 0;
        rel.size = byte_size;
        VkBufferMemoryBarrier2 barriers[2] = {host_bmb, rel};
        VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_dep.bufferMemoryBarrierCount = 2;
        post_dep.pBufferMemoryBarriers = barriers;
        vk.vkCmdPipelineBarrier2(cmd, &post_dep);
      } else {
        VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_dep.bufferMemoryBarrierCount = 1;
        post_dep.pBufferMemoryBarriers = &host_bmb;
        vk.vkCmdPipelineBarrier2(cmd, &post_dep);
      }
      group_rgb_reads.push_back(std::move(rgb_dst));
    }

    // Optional AOV readback staging
    if (!aovs.empty()) {
      for (uint32_t k = 0; k < K; ++k) {
        CameraSlot& cs = *pending[k].active_slot;
        auto& lay = pending[k].layouts;
        for (const auto& aov_name : aovs) {
          const rhi::Image2D* img = nullptr;
          VkImageLayout* tracked = nullptr;
          uint32_t ch = 4;
          bool is_f32 = false;
          if (aov_name == "hdr") {
            img = &cs.denoised_hdr; tracked = &lay.denoised_hdr; ch = 4;
          } else if (aov_name == "base_color") {
            img = &cs.aov_base_color; tracked = &lay.aov_base_color; ch = 4;
          } else if (aov_name == "diffuse_albedo") {
            img = &cs.diffuse_albedo; tracked = &lay.diffuse_albedo; ch = 4;
          } else if (aov_name == "normal_roughness") {
            img = &cs.normal_roughness; tracked = &lay.normal_roughness; ch = 4;
          } else if (aov_name == "material") {
            img = &cs.aov_material; tracked = &lay.aov_material; ch = 4;
          } else if (aov_name == "irradiance") {
            img = &cs.aov_irradiance; tracked = &lay.aov_irradiance; ch = 4;
          } else if (aov_name == "motion") {
            img = &cs.motion_vectors; tracked = &lay.motion_vectors; ch = 2;
          } else if (aov_name == "depth") {
            img = &cs.depth; tracked = &lay.depth; ch = 1; is_f32 = true;
          }
          if (!img) continue;

          img->transition_staged(
              cmd, *tracked, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
              VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT,
              VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

          VkDeviceSize aov_bytes =
              static_cast<VkDeviceSize>(total_pixels) * ch * (is_f32 ? sizeof(float) : sizeof(uint16_t));
          PendingAovRead ar;
          ar.out_index = out_indices[k];
          ar.width = W;
          ar.height = H;
          ar.name = aov_name;
          ar.channels = ch;
          ar.is_f32 = is_f32;
          ar.staging = rhi::Buffer(
              *rt_, aov_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
              VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);

          VkBufferImageCopy2 reg{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
          reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
          reg.imageExtent = {W, H, 1};
          VkCopyImageToBufferInfo2 ci{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
          ci.srcImage = img->handle();
          ci.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
          ci.dstBuffer = ar.staging.handle();
          ci.regionCount = 1;
          ci.pRegions = &reg;
          vk.vkCmdCopyImageToBuffer2(cmd, &ci);

          VkBufferMemoryBarrier2 hb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
          hb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
          hb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
          hb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
          hb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
          hb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          hb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          hb.buffer = ar.staging.handle();
          hb.offset = 0;
          hb.size = aov_bytes;
          VkDependencyInfo hd{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
          hd.bufferMemoryBarrierCount = 1;
          hd.pBufferMemoryBarriers = &hb;
          vk.vkCmdPipelineBarrier2(cmd, &hd);

          group_aov_reads.push_back(std::move(ar));
        }
      }
    }

    // Pre-reserve post-commit containers BEFORE vkQueueSubmit2 so post-commit publication cannot throw (Codex M2 P0-2)
    batch.rgb_reads.reserve(batch.rgb_reads.size() + group_rgb_reads.size());
    batch.aov_reads.reserve(batch.aov_reads.size() + group_aov_reads.size());
    camera_slots_.reserve(camera_slots_.size() + K);
    for (uint32_t k = 0; k < K; ++k) {
      CameraSlot& s = *pending[k].active_slot;
      s.prev_instance_models.reserve(curr_motion_keys.size());
      s.prev_mesh_topology_rev.reserve(curr_motion_keys.size());
      s.prev_mesh_vertex_rev.reserve(curr_motion_keys.size());
    }

    const auto t_post_end = Clock::now();
    const uint64_t tv = ring_->commit(slot_rec);
    committed = true;
    scene_->commit_sync(sync_tx);
    const auto t_submit_end = Clock::now();

    last_probe_timeline_ = tv;
    batch.timeline_value = tv;
    for (uint32_t k = 0; k < K; ++k) {
      auto& pv = pending[k];
      if (pv.staged_new_slot) {
        camera_slots_[pv.camera_id] = std::move(pv.staged_new_slot);
        pv.active_slot = camera_slots_[pv.camera_id].get();
      }
      CameraSlot& s = *pv.active_slot;
      s.spec_key = pv.spec_key;
      s.color_hdr.set_tracked_layout(pv.layouts.color_hdr);
      s.denoised_hdr.set_tracked_layout(pv.layouts.denoised_hdr);
      s.diffuse_albedo.set_tracked_layout(pv.layouts.diffuse_albedo);
      s.specular_albedo.set_tracked_layout(pv.layouts.specular_albedo);
      s.normal_roughness.set_tracked_layout(pv.layouts.normal_roughness);
      s.depth.set_tracked_layout(pv.layouts.depth);
      s.motion_vectors.set_tracked_layout(pv.layouts.motion_vectors);
      s.specular_hit_dist.set_tracked_layout(pv.layouts.specular_hit_dist);
      s.visibility.set_tracked_layout(pv.layouts.visibility);
      s.aov_material.set_tracked_layout(pv.layouts.aov_material);
      s.aov_irradiance.set_tracked_layout(pv.layouts.aov_irradiance);
      s.aov_base_color.set_tracked_layout(pv.layouts.aov_base_color);
      s.needs_reset = false;
      s.history_frames = pv.reset_this_frame ? 1 : (s.history_frames + 1);

      // Update per-camera previous transforms, topology revisions & vertex revisions
      std::memcpy(s.prev_clip_from_world.data(), glm::value_ptr(pv.clip_from_world), sizeof(float) * 16);
      s.has_prev_camera = true;
      s.prev_instance_models.clear();
      s.prev_mesh_topology_rev.clear();
      s.prev_mesh_vertex_rev.clear();
      for (const auto& mk : curr_motion_keys) {
        s.prev_instance_models[mk.instance_raw] = mk.model;
        s.prev_mesh_topology_rev[mk.mesh_slot] = mk.topology_revision;
        s.prev_mesh_vertex_rev[mk.mesh_slot] = mk.vertex_revision;
      }

      if (!output_rgb_cuda_.empty()) {
        output_rgb_cuda_[k]->set_released_to_external(true);
        const uint32_t out_idx = out_indices[k];
        if (out_idx < last_batch_cuda_views_.size()) {
          CudaViewLease lease;
          lease.buffer = output_rgb_cuda_[k];
          lease.timeline_sem = cuda_ext_sem_;
          lease.width = W;
          lease.height = H;
          lease.channels = 3;
          lease.timeline_value = tv;
          last_batch_cuda_views_[out_idx] = std::move(lease);
        }
      }
    }

    stats_.output_frames += K;
    stats_.path_samples += static_cast<uint64_t>(K) * budget.indirect_samples;
    stats_.dlss_evaluations += (effective_mode == DenoiserMode::DlssRayReconstruction) ? K : 0;
    stats_.history_commits += K;
    stats_.dynamic_blas_refits += sync_tx.stats.blas_refits;
    stats_.dynamic_blas_builds += sync_tx.stats.dynamic_blas_builds;

    batch.timing.prepare_ms += elapsed_ms(t_start, t_prep);
    batch.timing.record_pre_ngx_ms += elapsed_ms(t_pre_start, t_ngx_start);
    batch.timing.ngx_evaluate_cpu_ms += ngx_cpu_ms;
    batch.timing.record_post_ngx_ms += elapsed_ms(t_ngx_end, t_post_end);
    batch.timing.queue_submit_ms += elapsed_ms(t_post_end, t_submit_end);
    batch.timing.dlss_executed =
        batch.timing.dlss_executed || (effective_mode == DenoiserMode::DlssRayReconstruction);

    for (auto& r : group_rgb_reads) batch.rgb_reads.push_back(std::move(r));
    for (auto& a : group_aov_reads) batch.aov_reads.push_back(std::move(a));
    handed_off = true;
  } catch (...) {
    if (!committed) {
      scene_->abort_sync(sync_tx);
      ring_->abort_slot(slot_rec);
    }
    throw;
  }
}

CollectBatchResult Renderer::collect_into_locked(RenderTicket& ticket,
                                                 const std::vector<uint8_t*>& out_rgb_ptrs,
                                                 const std::vector<size_t>& out_rgb_byte_sizes,
                                                 int64_t timeout_ms) {
  if (!ticket.active || ticket.renderer_id != renderer_id_ || !pending_ticket_ ||
      pending_ticket_->renderer_id != renderer_id_ ||
      pending_ticket_->ticket_id != ticket.ticket_id) {
    throw std::invalid_argument(
        "collect_into: invalid, cross-renderer, stale, or already-collected RenderTicket.");
  }
  if (out_rgb_ptrs.size() != pending_ticket_->view_count ||
      out_rgb_byte_sizes.size() != pending_ticket_->view_count) {
    throw std::invalid_argument("collect_into: out_rgb_ptrs length must match ticket view_count.");
  }
  for (size_t i = 0; i < out_rgb_ptrs.size(); ++i) {
    if (!out_rgb_ptrs[i]) {
      throw std::invalid_argument("collect_into: null output buffer at index " + std::to_string(i));
    }
  }
  // Authoritatively verify destination buffer capacities against pending_ticket_ BEFORE waiting/copying (Codex M2 P0-1)
  for (const auto& rr : pending_ticket_->rgb_reads) {
    if (rr.out_index >= out_rgb_byte_sizes.size() ||
        out_rgb_byte_sizes[rr.out_index] < static_cast<size_t>(rr.byte_size)) {
      throw std::invalid_argument(
          "collect_into: destination buffer too small for pending batch view at index " +
          std::to_string(rr.out_index));
    }
  }

  const auto t_wait_start = Clock::now();
  const uint64_t timeout_ns =
      (timeout_ms < 0) ? UINT64_MAX : static_cast<uint64_t>(timeout_ms) * 1000000ull;
  if (!ring_->wait(pending_ticket_->timeline_value, timeout_ns)) {
    CollectBatchResult timed_out;
    timed_out.completed = false;
    timed_out.timeline_value = pending_ticket_->timeline_value;
    return timed_out;
  }
  const auto t_wait_end = Clock::now();

  auto batch = std::move(pending_ticket_);
  ticket.active = false;
  scene_->collect_garbage(batch->timeline_value);

  CollectBatchResult result;
  result.completed = true;
  result.timeline_value = batch->timeline_value;
  result.aovs.resize(batch->view_count);

  for (auto& rr : batch->rgb_reads) {
    rhi::Buffer& src_buf = rr.uses_shared_staging ? staging_rgb_[rr.shared_slot_k] : rr.owned_staging;
    src_buf.invalidate(0, rr.byte_size);
    std::memcpy(out_rgb_ptrs[rr.out_index], src_buf.mapped(), static_cast<size_t>(rr.byte_size));
  }

  for (auto& ar : batch->aov_reads) {
    ar.staging.invalidate();
    AovBuffer ab;
    ab.width = ar.width;
    ab.height = ar.height;
    ab.channels = ar.channels;
    const size_t n_elems = static_cast<size_t>(ar.width) * static_cast<size_t>(ar.height) * ar.channels;
    ab.data.resize(n_elems);
    if (ar.is_f32) {
      std::memcpy(ab.data.data(), ar.staging.mapped(), n_elems * sizeof(float));
    } else {
      const auto* src = static_cast<const uint16_t*>(ar.staging.mapped());
      for (size_t i = 0; i < n_elems; ++i) ab.data[i] = half_to_float(src[i]);
    }
    result.aovs[ar.out_index][ar.name] = std::move(ab);
  }

  const auto t_readback_end = Clock::now();
  result.timing = batch->timing;
  result.timing.gpu_wait_ms += elapsed_ms(t_wait_start, t_wait_end);
  result.timing.readback_copy_ms += elapsed_ms(t_wait_end, t_readback_end);
  result.timing.total_ms = elapsed_ms(batch->start_time, t_readback_end);
  return result;
}

// ---------------------------------------------------------------------------
// M0 probe (retained intact for regression testing)
// ---------------------------------------------------------------------------
ProbeBatchResult Renderer::run_m0_probe(
    const std::vector<CameraSpec>& views, const RenderBudget& budget, uint32_t frame_index) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  if (pending_ticket_) {
    throw std::runtime_error("run_m0_probe: pending async RenderTicket must be collected or cancelled first.");
  }
  if (views.empty()) {
    throw std::invalid_argument("run_m0_probe: views must not be empty.");
  }

  const auto t_start = Clock::now();
  const uint32_t W = views[0].width;
  const uint32_t H = views[0].height;
  const auto& lim = rt_->limits();
  if (W == 0 || H == 0) {
    throw std::invalid_argument("run_m0_probe: width and height must be positive.");
  }
  if (W > lim.maxImageDimension2D || H > lim.maxImageDimension2D) {
    throw std::invalid_argument("run_m0_probe: image dimensions exceed device maxImageDimension2D.");
  }
  const uint64_t total_pixels = static_cast<uint64_t>(W) * static_cast<uint64_t>(H);
  if ((total_pixels % 4ull) != 0) {
    throw std::invalid_argument("run_m0_probe: width*height must be divisible by 4.");
  }
  const uint64_t byte_size_u64 = total_pixels * 3ull;
  if (byte_size_u64 > static_cast<uint64_t>(lim.maxStorageBufferRange)) {
    throw std::invalid_argument("run_m0_probe: RGB8 output exceeds device maxStorageBufferRange.");
  }
  const uint64_t pixel_groups_u64 = total_pixels / 4ull;
  const uint64_t dispatch_groups_u64 = (pixel_groups_u64 + 255ull) / 256ull;
  if (dispatch_groups_u64 > static_cast<uint64_t>(lim.maxComputeWorkGroupCount[0])) {
    throw std::invalid_argument("run_m0_probe: pack dispatch exceeds device maxComputeWorkGroupCount[0].");
  }

  std::unordered_set<std::string> seen_ids;
  for (const auto& v : views) {
    if (v.camera_id.empty()) {
      throw std::invalid_argument("run_m0_probe: camera_id must not be empty.");
    }
    if (!seen_ids.insert(v.camera_id).second) {
      throw std::invalid_argument("run_m0_probe: duplicate camera_id in batch: " + v.camera_id);
    }
    if (v.width != W || v.height != H) {
      throw std::invalid_argument("run_m0_probe: all views in a probe batch must share (width, height).");
    }
  }

  DenoiserMode effective_mode =
      (config_.denoiser == DenoiserMode::Off) ? DenoiserMode::Off : budget.denoiser;
  if (effective_mode == DenoiserMode::DlssRayReconstruction && !rt_->has_dlss_rr()) {
    if (config_.require_dlss) {
      throw std::runtime_error("run_m0_probe: DLSS-RR required but unavailable.");
    }
    effective_mode = DenoiserMode::Off;
  }

  const uint32_t K = static_cast<uint32_t>(views.size());
  ensure_probe_pipelines(K);
  ensure_output_buffers(K, W, H);

  if (!output_rgb_cuda_.empty()) {
    for (uint32_t k = 0; k < K; ++k) {
      if (output_rgb_cuda_[k]->released_to_external()) {
        output_rgb_cuda_[k]->wait_consumer_complete();
      }
    }
  }

  struct PendingView {
    std::string camera_id;
    CameraSpecKey spec_key;
    CameraSlot* active_slot = nullptr;
    std::unique_ptr<CameraSlot> staged_new_slot;
    StagedSlotLayouts layouts;
    bool reset_this_frame = false;
  };
  std::vector<PendingView> pending(K);

  bool waited_for_rebuild = false;
  for (uint32_t k = 0; k < K; ++k) {
    auto& pv = pending[k];
    pv.camera_id = views[k].camera_id;
    pv.spec_key = CameraSpecKey::from_spec(views[k]);
    auto it = camera_slots_.find(pv.camera_id);
    CameraSlot* existing = (it != camera_slots_.end()) ? it->second.get() : nullptr;

    const bool need_rebuild =
        (!existing) ||
        (existing->spec_key.width != W || existing->spec_key.height != H) ||
        (!existing->denoiser || existing->denoiser->mode() != effective_mode);

    if (need_rebuild) {
      if (!waited_for_rebuild) {
        ring_->wait_all();
        waited_for_rebuild = true;
      }
      auto ns = std::make_unique<CameraSlot>();
      ns->spec_key = pv.spec_key;
      const VkImageUsageFlags hdr_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      const VkImageUsageFlags guide_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      ns->color_hdr = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, hdr_usage);
      ns->denoised_hdr = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, hdr_usage);
      ns->diffuse_albedo = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, guide_usage);
      ns->specular_albedo = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, guide_usage);
      ns->normal_roughness = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, guide_usage);
      ns->depth = rhi::Image2D(*rt_, W, H, VK_FORMAT_R32_SFLOAT, guide_usage);
      ns->motion_vectors = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16G16_SFLOAT, guide_usage);
      ns->specular_hit_dist = rhi::Image2D(*rt_, W, H, VK_FORMAT_R16_SFLOAT, guide_usage);
      if (effective_mode == DenoiserMode::DlssRayReconstruction) {
        ns->denoiser = std::make_unique<rhi::DlssRrDenoiser>(*rt_);
      } else {
        ns->denoiser = std::make_unique<rhi::PassthroughDenoiser>(*rt_);
      }
      ns->needs_reset = true;
      ns->history_frames = 0;
      pv.active_slot = ns.get();
      pv.staged_new_slot = std::move(ns);
      pv.reset_this_frame = true;
    } else {
      pv.active_slot = existing;
      pv.layouts.color_hdr = existing->color_hdr.layout();
      pv.layouts.denoised_hdr = existing->denoised_hdr.layout();
      pv.layouts.diffuse_albedo = existing->diffuse_albedo.layout();
      pv.layouts.specular_albedo = existing->specular_albedo.layout();
      pv.layouts.normal_roughness = existing->normal_roughness.layout();
      pv.layouts.depth = existing->depth.layout();
      pv.layouts.motion_vectors = existing->motion_vectors.layout();
      pv.layouts.specular_hit_dist = existing->specular_hit_dist.layout();
      const bool intrinsics_changed = !(existing->spec_key == pv.spec_key);
      pv.reset_this_frame = existing->needs_reset || views[k].reset_history || intrinsics_changed;
    }
  }

  auto slot_rec = ring_->begin_slot();
  VkCommandBuffer cmd = slot_rec.cmd;
  const auto& vk = rt_->vk();
  const auto t_prep = Clock::now();
  const auto t_pre_start = Clock::now();
  bool committed = false;
  double ngx_cpu_ms = 0.0;

  try {
    for (uint32_t k = 0; k < K; ++k) {
      if (pending[k].staged_new_slot) {
        pending[k].active_slot->denoiser->ensure_size(cmd, W, H, /*use_hw_depth=*/false);
      }
    }

    for (uint32_t k = 0; k < K; ++k) {
      CameraSlot& cam_slot = *pending[k].active_slot;
      auto& lay = pending[k].layouts;
      VkDescriptorImageInfo img_infos[8]{
          {VK_NULL_HANDLE, cam_slot.color_hdr.view(), VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, cam_slot.denoised_hdr.view(), VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, cam_slot.diffuse_albedo.view(), VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, cam_slot.specular_albedo.view(), VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, cam_slot.normal_roughness.view(), VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, cam_slot.depth.view(), VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, cam_slot.motion_vectors.view(), VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, cam_slot.specular_hit_dist.view(), VK_IMAGE_LAYOUT_GENERAL},
      };
      VkBuffer out_buf = !output_rgb_cuda_.empty() ? output_rgb_cuda_[k]->vk_buffer()
                                                   : output_rgb_vma_[k].handle();
      VkDescriptorBufferInfo buf_info{out_buf, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet writes[9]{};
      for (uint32_t b = 0; b < 8; ++b) {
        writes[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, probe_.desc_sets[k], b, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img_infos[b], nullptr, nullptr};
      }
      writes[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, probe_.desc_sets[k], 8, 0, 1,
                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buf_info, nullptr};
      vk.vkUpdateDescriptorSets(rt_->device(), 9, writes, 0, nullptr);

      auto to_gen = [&](const rhi::Image2D& img, VkImageLayout& tracked) {
        img.transition_staged(cmd, tracked,
                              VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                              VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                                  VK_ACCESS_2_TRANSFER_READ_BIT,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                              VK_ACCESS_2_SHADER_WRITE_BIT);
      };
      to_gen(cam_slot.color_hdr, lay.color_hdr);
      to_gen(cam_slot.diffuse_albedo, lay.diffuse_albedo);
      to_gen(cam_slot.specular_albedo, lay.specular_albedo);
      to_gen(cam_slot.normal_roughness, lay.normal_roughness);
      to_gen(cam_slot.depth, lay.depth);
      to_gen(cam_slot.motion_vectors, lay.motion_vectors);
      to_gen(cam_slot.specular_hit_dist, lay.specular_hit_dist);

      vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, probe_.synth_pipeline);
      vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, probe_.layout, 0, 1,
                                 &probe_.desc_sets[k], 0, nullptr);
      ProbePushConstants pc{W, H, k, frame_index};
      vk.vkCmdPushConstants(cmd, probe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      vk.vkCmdDispatch(cmd, (W + 15u) / 16u, (H + 15u) / 16u, 1u);
    }

    const auto t_ngx_start = Clock::now();
    for (uint32_t k = 0; k < K; ++k) {
      CameraSlot& cam_slot = *pending[k].active_slot;
      auto& lay = pending[k].layouts;
      rhi::DenoiserInputs di{};
      di.color_hdr = &cam_slot.color_hdr;
      di.output_hdr = &cam_slot.denoised_hdr;
      di.diffuse_albedo = &cam_slot.diffuse_albedo;
      di.specular_albedo = &cam_slot.specular_albedo;
      di.normal_roughness = &cam_slot.normal_roughness;
      di.depth = &cam_slot.depth;
      di.motion_vectors = &cam_slot.motion_vectors;
      di.specular_hit_dist = &cam_slot.specular_hit_dist;
      di.color_layout = &lay.color_hdr;
      di.output_layout = &lay.denoised_hdr;
      di.diffuse_layout = &lay.diffuse_albedo;
      di.specular_layout = &lay.specular_albedo;
      di.normal_rough_layout = &lay.normal_roughness;
      di.depth_layout = &lay.depth;
      di.motion_layout = &lay.motion_vectors;
      di.spec_hit_layout = &lay.specular_hit_dist;
      di.width = W;
      di.height = H;
      di.reset_history = pending[k].reset_this_frame;
      di.use_hw_depth = false;
      cam_slot.denoiser->evaluate(cmd, di);
    }
    const auto t_ngx_end = Clock::now();
    ngx_cpu_ms = elapsed_ms(t_ngx_start, t_ngx_end);

    const uint32_t dispatch_groups = static_cast<uint32_t>(dispatch_groups_u64);
    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(byte_size_u64);
    for (uint32_t k = 0; k < K; ++k) {
      VkBuffer out_buf = !output_rgb_cuda_.empty() ? output_rgb_cuda_[k]->vk_buffer()
                                                   : output_rgb_vma_[k].handle();
      if (!output_rgb_cuda_.empty() && output_rgb_cuda_[k]->released_to_external()) {
        VkBufferMemoryBarrier2 acq{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        acq.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        acq.srcAccessMask = VK_ACCESS_2_NONE;
        acq.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        acq.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        acq.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        acq.dstQueueFamilyIndex = rt_->queue_family();
        acq.buffer = out_buf;
        acq.offset = 0;
        acq.size = byte_size;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.bufferMemoryBarrierCount = 1;
        dep.pBufferMemoryBarriers = &acq;
        vk.vkCmdPipelineBarrier2(cmd, &dep);
      }

      vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, probe_.pack_pipeline);
      vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, probe_.layout, 0, 1,
                                 &probe_.desc_sets[k], 0, nullptr);
      ProbePushConstants pc{W, H, k, frame_index};
      vk.vkCmdPushConstants(cmd, probe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      vk.vkCmdDispatch(cmd, dispatch_groups, 1u, 1u);

      VkBufferMemoryBarrier2 pre_copy[2]{};
      pre_copy[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
      pre_copy[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      pre_copy[0].srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
      pre_copy[0].dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
      pre_copy[0].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
      pre_copy[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre_copy[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre_copy[0].buffer = out_buf;
      pre_copy[0].offset = 0;
      pre_copy[0].size = byte_size;

      pre_copy[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
      pre_copy[1].srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
      pre_copy[1].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT;
      pre_copy[1].dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
      pre_copy[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      pre_copy[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre_copy[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      pre_copy[1].buffer = staging_rgb_[k].handle();
      pre_copy[1].offset = 0;
      pre_copy[1].size = byte_size;

      VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      dep.bufferMemoryBarrierCount = 2;
      dep.pBufferMemoryBarriers = pre_copy;
      vk.vkCmdPipelineBarrier2(cmd, &dep);

      VkBufferCopy2 region{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
      region.size = byte_size;
      VkCopyBufferInfo2 copy_info{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
      copy_info.srcBuffer = out_buf;
      copy_info.dstBuffer = staging_rgb_[k].handle();
      copy_info.regionCount = 1;
      copy_info.pRegions = &region;
      vk.vkCmdCopyBuffer2(cmd, &copy_info);

      VkBufferMemoryBarrier2 host_bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
      host_bmb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
      host_bmb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      host_bmb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      host_bmb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
      host_bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      host_bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      host_bmb.buffer = staging_rgb_[k].handle();
      host_bmb.offset = 0;
      host_bmb.size = byte_size;

      if (!output_rgb_cuda_.empty()) {
        VkBufferMemoryBarrier2 rel{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        rel.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        rel.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        rel.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
        rel.dstAccessMask = VK_ACCESS_2_NONE;
        rel.srcQueueFamilyIndex = rt_->queue_family();
        rel.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        rel.buffer = out_buf;
        rel.offset = 0;
        rel.size = byte_size;
        VkBufferMemoryBarrier2 barriers[2] = {host_bmb, rel};
        VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_dep.bufferMemoryBarrierCount = 2;
        post_dep.pBufferMemoryBarriers = barriers;
        vk.vkCmdPipelineBarrier2(cmd, &post_dep);
      } else {
        VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_dep.bufferMemoryBarrierCount = 1;
        post_dep.pBufferMemoryBarriers = &host_bmb;
        vk.vkCmdPipelineBarrier2(cmd, &post_dep);
      }
    }

    camera_slots_.reserve(camera_slots_.size() + K);

    const auto t_post_end = Clock::now();
    const uint64_t tv = ring_->commit(slot_rec);
    committed = true;
    const auto t_submit_end = Clock::now();

    last_probe_timeline_ = tv;
    for (uint32_t k = 0; k < K; ++k) {
      auto& pv = pending[k];
      if (pv.staged_new_slot) {
        camera_slots_[pv.camera_id] = std::move(pv.staged_new_slot);
        pv.active_slot = camera_slots_[pv.camera_id].get();
      }
      CameraSlot& s = *pv.active_slot;
      s.spec_key = pv.spec_key;
      s.color_hdr.set_tracked_layout(pv.layouts.color_hdr);
      s.denoised_hdr.set_tracked_layout(pv.layouts.denoised_hdr);
      s.diffuse_albedo.set_tracked_layout(pv.layouts.diffuse_albedo);
      s.specular_albedo.set_tracked_layout(pv.layouts.specular_albedo);
      s.normal_roughness.set_tracked_layout(pv.layouts.normal_roughness);
      s.depth.set_tracked_layout(pv.layouts.depth);
      s.motion_vectors.set_tracked_layout(pv.layouts.motion_vectors);
      s.specular_hit_dist.set_tracked_layout(pv.layouts.specular_hit_dist);
      s.needs_reset = false;
      s.history_frames = pv.reset_this_frame ? 1 : (s.history_frames + 1);
      if (!output_rgb_cuda_.empty()) output_rgb_cuda_[k]->set_released_to_external(true);
    }
    if (!output_rgb_cuda_.empty()) {
      last_batch_cuda_views_.resize(K);
      for (uint32_t k = 0; k < K; ++k) {
        CudaViewLease lease;
        lease.buffer = output_rgb_cuda_[k];
        lease.timeline_sem = cuda_ext_sem_;
        lease.width = W;
        lease.height = H;
        lease.channels = 3;
        lease.timeline_value = tv;
        last_batch_cuda_views_[k] = std::move(lease);
      }
    }

    stats_.output_frames += K;
    stats_.path_samples += static_cast<uint64_t>(K) * budget.indirect_samples;
    stats_.dlss_evaluations += (effective_mode == DenoiserMode::DlssRayReconstruction) ? K : 0;
    stats_.history_commits += K;

    ring_->wait(tv);
    const auto t_wait_end = Clock::now();

    ProbeBatchResult result;
    result.width = W;
    result.height = H;
    result.timeline_value = tv;
    result.rgb_images.resize(K);
    for (uint32_t k = 0; k < K; ++k) {
      staging_rgb_[k].invalidate(0, byte_size);
      result.rgb_images[k].resize(static_cast<size_t>(byte_size));
      std::memcpy(result.rgb_images[k].data(), staging_rgb_[k].mapped(), static_cast<size_t>(byte_size));
    }
    const auto t_readback_end = Clock::now();

    result.timing.prepare_ms = elapsed_ms(t_start, t_prep);
    result.timing.record_pre_ngx_ms = elapsed_ms(t_pre_start, t_ngx_start);
    result.timing.ngx_evaluate_cpu_ms = ngx_cpu_ms;
    result.timing.record_post_ngx_ms = elapsed_ms(t_ngx_end, t_post_end);
    result.timing.queue_submit_ms = elapsed_ms(t_post_end, t_submit_end);
    result.timing.gpu_wait_ms = elapsed_ms(t_submit_end, t_wait_end);
    result.timing.readback_copy_ms = elapsed_ms(t_wait_end, t_readback_end);
    result.timing.total_ms = elapsed_ms(t_start, t_readback_end);
    result.timing.view_count = K;
    result.timing.dlss_executed = (effective_mode == DenoiserMode::DlssRayReconstruction);
    return result;
  } catch (...) {
    if (!committed) ring_->abort_slot(slot_rec);
    throw;
  }
}

CudaViewLease Renderer::export_cuda_view(uint32_t view_index, uint64_t cuda_stream_handle) {
  std::lock_guard<std::mutex> lock(api_mutex_);
  ensure_open_locked();
  if (last_batch_cuda_views_.empty()) {
    throw std::runtime_error("CUDA export buffers are not enabled or no render has been executed yet.");
  }
  if (view_index >= last_batch_cuda_views_.size() || !last_batch_cuda_views_[view_index].buffer) {
    throw std::out_of_range("export_cuda_view: view_index out of range.");
  }
  CudaViewLease lease = last_batch_cuda_views_[view_index];
  lease.sync_on_stream(reinterpret_cast<void*>(static_cast<uintptr_t>(cuda_stream_handle)));
  return lease;
}

}  // namespace simoptica
