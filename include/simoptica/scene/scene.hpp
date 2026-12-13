// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <volk.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "simoptica/rhi/backend_runtime.hpp"
#include "simoptica/rhi/buffer.hpp"
#include "simoptica/rhi/image.hpp"
#include "simoptica/scene_types.hpp"
#include "simoptica/types.hpp"

namespace simoptica::scene {

struct AccelStructure {
  VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
  rhi::Buffer buffer;
  VkDeviceAddress device_address = 0;

  void reset(const rhi::BackendRuntime& rt) noexcept;
};

struct SyncStats {
  uint64_t blas_refits = 0;
  uint64_t blas_builds = 0;
  uint64_t dynamic_blas_builds = 0;
  bool tlas_rebuilt = false;
};

struct SyncTransaction {
  SyncStats stats{};
  bool prev_fallback_uploaded = false;
  bool prev_materials_dirty = false;
  bool prev_lights_dirty = false;
  bool prev_instances_dirty = false;
  bool prev_textures_dirty = false;
  struct TexTouch {
    uint32_t slot = 0;
    VkImageLayout prev_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  };
  struct MeshTouch {
    uint32_t slot = 0;
    bool prev_dirty_upload = false;
    bool prev_dirty_refit = false;
    bool prev_dirty_rebuild = false;
  };
  std::vector<TexTouch> touched_textures;
  std::vector<MeshTouch> touched_meshes;
  bool active = false;
};

// Manages all scene assets (textures, materials, meshes, instances, lights, environment,
// tonemap, BLAS/TLAS) with 64-bit generational handles and deferred GPU resource retirement.
class SceneManager {
 public:
  static constexpr uint32_t kMaxBindlessTextures = 512;

  explicit SceneManager(std::shared_ptr<rhi::BackendRuntime> rt,
                        MissingNormalMode missing_normal_mode = MissingNormalMode::CreaseSmooth,
                        float missing_normal_crease_deg = 40.0f);
  ~SceneManager() noexcept;

  SceneManager(const SceneManager&) = delete;
  SceneManager& operator=(const SceneManager&) = delete;

  // Textures
  TextureId create_texture(const uint8_t* pixels,
                           uint32_t width,
                           uint32_t height,
                           uint32_t channels,
                           bool srgb = true);
  void update_texture(TextureId id,
                      const uint8_t* pixels,
                      uint32_t width,
                      uint32_t height,
                      uint32_t channels);
  void destroy_texture(TextureId id);

  // Materials
  MaterialId create_material(const MaterialSpec& spec);
  void update_material(MaterialId id, const MaterialSpec& spec);
  void destroy_material(MaterialId id);

  // Meshes & GLB loading
  MeshId add_mesh(const std::vector<GpuVertex>& vertices,
                  const std::vector<uint32_t>& indices,
                  MaterialId material_id,
                  bool dynamic = false);
  std::vector<MeshId> load_glb(const std::string& path);

  // Fixed-topology deformation (T2 teabag, T3 cable) -> BLAS refit
  void update_mesh_vertices(MeshId id,
                            const float* positions_xyz,
                            const float* normals_xyz,
                            uint32_t vertex_count);

  // Dynamic topology/count surface (D1/T2 water) -> BLAS rebuild + topology_revision++
  void update_mesh_geometry(MeshId id,
                            const float* positions_xyz,
                            uint32_t vertex_count,
                            const uint32_t* indices,
                            uint32_t active_triangle_count,
                            const float* normals_xyz = nullptr,
                            bool topology_changed = true);
  void remove_mesh(MeshId id);

  // Instances
  InstanceId add_instance(MeshId mesh_id,
                          const std::array<float, 16>& model_col_major,
                          bool visible = true);
  void set_instance_transforms(const std::vector<InstanceId>& handles,
                               const std::vector<std::array<float, 16>>& matrices_col_major);
  void set_instance_visible(InstanceId id, bool visible);
  void remove_instance(InstanceId id);

  // Scene lighting / environment / tonemap
  void set_lights(const std::vector<LightSpec>& lights);
  void set_environment(const EnvironmentSpec& env);
  void set_tonemap(const TonemapSpec& tm);
  void clear_scene();

  // Pass 0: Transactional GPU sync (commit_sync after queue submit, abort_sync if recording fails).
  SyncTransaction sync_to_gpu(VkCommandBuffer cmd, uint64_t next_timeline_value);
  void commit_sync(SyncTransaction& tx) noexcept;
  void abort_sync(SyncTransaction& tx) noexcept;

  // Reclaims deferred staging/retired GPU resources whose timeline has completed.
  void collect_garbage(uint64_t completed_timeline_value);

  // Scene state accessors for Pass 1-5 & per-camera history
  uint64_t scene_revision() const { return scene_revision_; }
  uint32_t max_material_surface_index() const;
  const EnvironmentSpec& environment() const { return environment_; }
  const TonemapSpec& tonemap() const { return tonemap_; }
  uint32_t active_instance_count() const { return static_cast<uint32_t>(gpu_instances_cpu_.size()); }
  uint32_t active_light_count() const { return static_cast<uint32_t>(gpu_lights_cpu_.size()); }
  uint32_t active_material_count() const { return static_cast<uint32_t>(gpu_materials_cpu_.size()); }

  // Per-camera motion-vector state snapshot helpers
  struct InstanceMotionKey {
    uint64_t instance_raw = 0;
    uint32_t mesh_slot = 0;
    uint64_t topology_revision = 0;
    uint64_t vertex_revision = 1;
    std::array<float, 16> model{};
    bool has_prev_verts = false;
  };
  std::vector<InstanceMotionKey> current_instance_motion_keys() const;

  // GPU resource getters (valid after sync_to_gpu)
  VkAccelerationStructureKHR tlas() const { return tlas_slots_[active_tlas_slot_].tlas.handle; }
  VkBuffer instance_buffer() const { return instance_ssbo_.handle(); }
  VkBuffer material_buffer() const { return material_ssbo_.handle(); }
  VkBuffer light_buffer() const { return light_ssbo_.handle(); }
  VkSampler default_sampler() const { return default_sampler_; }
  const std::vector<VkDescriptorImageInfo>& bindless_texture_infos() const { return bindless_infos_; }
  bool textures_descriptor_dirty() const { return textures_dirty_; }
  void clear_textures_descriptor_dirty() { textures_dirty_ = false; }

 private:
  struct TextureRecord {
    uint32_t generation = 1;
    bool alive = false;
    uint32_t ref_count = 0;
    bool pending_destroy = false;
    uint32_t width = 0;
    uint32_t height = 0;
    bool srgb = true;
    rhi::Image2D image;
    std::vector<uint8_t> pending_pixels;
    bool dirty_upload = false;
  };

  struct MaterialRecord {
    uint32_t generation = 1;
    bool alive = false;
    MaterialSpec spec;
  };

  struct MeshRecord {
    uint32_t generation = 1;
    bool alive = false;
    bool dynamic = false;
    MaterialId material_id{};
    uint64_t topology_revision = 1;
    uint64_t vertex_revision = 1;

    std::vector<GpuVertex> cpu_vertices;
    std::vector<GpuVertex> cpu_prev_vertices;
    std::vector<uint32_t> cpu_indices;
    uint32_t active_triangle_count = 0;
    uint32_t gpu_vertex_capacity = 0;
    uint32_t gpu_index_capacity = 0;
    bool has_prev_verts = false;

    bool dirty_upload = false;
    bool dirty_refit = false;
    bool dirty_rebuild = false;

    rhi::Buffer vertex_buf;
    rhi::Buffer prev_vertex_buf;
    rhi::Buffer index_buf;
    AccelStructure blas;
  };

  struct InstanceRecord {
    uint32_t generation = 1;
    bool alive = false;
    MeshId mesh_id{};
    std::array<float, 16> model{};
    bool visible = true;
  };

  struct RetiredResource {
    uint64_t retire_timeline = 0;
    rhi::Buffer buffer;
    rhi::Image2D image;
    VkAccelerationStructureKHR accel = VK_NULL_HANDLE;
  };

  void retire_buffer(rhi::Buffer&& buf, uint64_t timeline);
  void retire_image(rhi::Image2D&& img, uint64_t timeline);
  void retire_accel(AccelStructure& as, uint64_t timeline);

  int32_t resolve_texture_slot(TextureId id) const;
  void inc_material_tex_refs(const MaterialSpec& spec, int delta);
  void build_or_update_blas(VkCommandBuffer cmd, MeshRecord& mesh, bool rebuild, uint64_t tv);
  void ensure_scratch_buffer(VkDeviceSize min_size, uint64_t tv);
  void create_fallback_texture();

  std::shared_ptr<rhi::BackendRuntime> rt_;
  MissingNormalMode missing_normal_mode_ = MissingNormalMode::CreaseSmooth;
  float missing_normal_crease_deg_ = 40.0f;
  VkSampler default_sampler_ = VK_NULL_HANDLE;
  rhi::Image2D fallback_white_image_;

  std::vector<TextureRecord> textures_;
  std::vector<MaterialRecord> materials_;
  std::vector<MeshRecord> meshes_;
  std::vector<InstanceRecord> instances_;

  std::vector<LightSpec> lights_;
  EnvironmentSpec environment_{};
  TonemapSpec tonemap_{};

  uint64_t scene_revision_ = 1;
  uint32_t next_generation_ = 1;
  uint32_t max_material_surface_index_ = 1;
  bool materials_dirty_ = true;
  bool lights_dirty_ = true;
  bool instances_dirty_ = true;
  bool textures_dirty_ = true;
  bool fallback_uploaded_ = false;

  // Packed GPU tables rebuilt when dirty
  std::vector<GpuMaterial> gpu_materials_cpu_;
  std::vector<GpuLight> gpu_lights_cpu_;
  std::vector<GpuInstance> gpu_instances_cpu_;
  std::vector<uint32_t> active_instance_slots_;
  std::unordered_map<uint32_t, uint32_t> material_slot_to_gpu_index_;

  struct TlasSlot {
    rhi::Buffer instances_buf;
    AccelStructure tlas;
    VkDeviceSize as_size = 0;
    uint64_t last_use_timeline = 0;
  };

  rhi::Buffer material_ssbo_;
  rhi::Buffer light_ssbo_;
  rhi::Buffer instance_ssbo_;
  rhi::Buffer blas_scratch_buf_;
  TlasSlot tlas_slots_[2];
  uint32_t active_tlas_slot_ = 0;
  uint64_t last_completed_timeline_ = 0;

  std::vector<VkDescriptorImageInfo> bindless_infos_;
  std::vector<RetiredResource> retired_;
};

}  // namespace simoptica::scene
