// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "simoptica/types.hpp"

namespace simoptica {

enum class AlphaMode : uint32_t {
  Opaque = 0,
  Mask = 1,
  Blend = 2,
};

enum class LightType : uint32_t {
  Directional = 0,
  Point = 1,
  Spot = 2,
};

enum class TonemapMethod : uint32_t {
  Linear = 0,
  Aces = 1,
  Clip = 2,
  KhronosPbrNeutral = 3,
  AgX = 4,
};

struct TextureTransform {
  std::array<float, 2> offset = {0.0f, 0.0f};
  std::array<float, 2> scale = {1.0f, 1.0f};
  float rotation = 0.0f;  // radians
};

struct MaterialSpec {
  std::array<float, 4> base_color = {0.8f, 0.8f, 0.8f, 1.0f};
  std::array<float, 3> emissive = {0.0f, 0.0f, 0.0f};
  float metallic = 0.0f;
  float roughness = 0.5f;
  float ior = 1.5f;
  float transmission = 0.0f;
  std::array<float, 3> specular_color = {1.0f, 1.0f, 1.0f};
  float specular_factor = 1.0f;
  std::array<float, 3> attenuation_color = {1.0f, 1.0f, 1.0f};
  float attenuation_distance = 1.0e6f;  // +inf equivalent
  float clearcoat_factor = 0.0f;
  float clearcoat_roughness = 0.0f;
  float normal_scale = 1.0f;
  float occlusion_strength = 1.0f;
  AlphaMode alpha_mode = AlphaMode::Opaque;
  float alpha_cutoff = 0.5f;
  bool double_sided = false;
  uint32_t max_surface_index = 1;  // Per-material max bounce depth (SIMOPTICA_materials_pathtracing.maxBounces)

  TextureId base_color_texture{};
  TextureId normal_texture{};
  TextureId metallic_roughness_texture{};
  TextureId emissive_texture{};
  TextureId occlusion_texture{};
  TextureId transmission_texture{};
  TextureId clearcoat_texture{};
  TextureId clearcoat_roughness_texture{};
  TextureTransform uv_transform{};
};

struct LightSpec {
  LightType type = LightType::Point;
  std::array<float, 3> position = {0.0f, 2.0f, 0.0f};
  std::array<float, 3> direction = {0.0f, -1.0f, 0.0f};  // normalized when use_euler == false
  std::array<float, 3> rotation_deg = {0.0f, 0.0f, 0.0f};
  bool use_euler = false;
  std::array<float, 3> color = {1.0f, 1.0f, 1.0f};
  float intensity = 1.0f;
  float radius = 0.0f;
  float range = 0.0f;               // 0 = infinite
  uint32_t attenuation_mode = 2;    // 0=none, 1=linear range, 2=1/(1+d^2), 3=physical 1/(d^2+0.01)
  float inner_cone_deg = 0.0f;
  float outer_cone_deg = 45.0f;
  bool enabled = true;
};

struct EnvironmentSpec {
  std::array<float, 3> ambient_color = {0.0f, 0.0f, 0.0f};
  float ambient_intensity = 0.0f;
  std::array<float, 3> sky_zenith = {0.0f, 0.0f, 0.0f};
  std::array<float, 3> sky_horizon = {0.0f, 0.0f, 0.0f};
  std::array<float, 3> sky_ground = {0.0f, 0.0f, 0.0f};
  bool enabled = false;
};

struct TonemapSpec {
  TonemapMethod method = TonemapMethod::Clip;
  float exposure = 1.0f;          // linear exposure scale (in Clip/booth mode: EV or direct multiplier)
  bool exposure_is_ev = false;    // when false: direct linear gain; when true: 2^exposure
  float temperature = 6500.0f;    // Kelvin (Planckian D65 default)
  float tint = 0.0f;              // Duv
  float brightness = 1.0f;
  float contrast = 1.0f;
  float saturation = 1.0f;
  float vignette = 0.0f;
  bool active = true;
};

// ---------------------------------------------------------------------------
// GPU-aligned ABI structs matching shaders/simoptica_common.slang byte-for-byte
// ---------------------------------------------------------------------------
struct alignas(16) GpuVertex {
  float px, py, pz, u;
  float nx, ny, nz, v;
};
static_assert(sizeof(GpuVertex) == 32, "GpuVertex must be 32 bytes");

struct alignas(16) GpuMaterial {
  float base_color[4];
  float emissive[3];
  float roughness;

  float metallic;
  float ior;
  float transmission;
  float alpha_cutoff;

  float specular_color[3];
  float specular_factor;

  float attenuation_color[3];
  float attenuation_distance;

  float clearcoat_factor;
  float clearcoat_roughness;
  float normal_scale;
  uint32_t flags;  // bits 0..1: alpha_mode, bit 2: double_sided, bits 8..15: max_surface_index

  int32_t base_color_tex;
  int32_t normal_tex;
  int32_t mr_tex;
  int32_t emissive_tex;

  int32_t transmission_tex;
  int32_t clearcoat_tex;
  int32_t clearcoat_rough_tex;
  int32_t occlusion_tex;

  float uv_m00, uv_m01, uv_tx, uv_m10;
  float uv_m11, uv_ty, occlusion_strength, pad0;
};
static_assert(sizeof(GpuMaterial) == 160, "GpuMaterial must be 160 bytes");

struct alignas(16) GpuInstance {
  float model[16];          // column-major 4x4
  float inv_trans_3x4[12];  // 3 column-major vec4s for normal transform
  uint64_t vertex_bda;
  uint64_t prev_vertex_bda;
  uint64_t index_bda;
  uint32_t material_index;
  uint32_t mesh_slot;
  uint32_t triangle_count;
  uint32_t flags;  // bit 0: visible, bit 1: has_prev_verts
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(GpuInstance) == 160, "GpuInstance must be 160 bytes");

struct alignas(16) GpuInstancePrev {
  float prev_model[16];
  uint32_t valid_motion;
  uint32_t has_prev_verts;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(GpuInstancePrev) == 80, "GpuInstancePrev must be 80 bytes");

struct alignas(16) GpuLight {
  float position[3];
  uint32_t type;
  float direction[3];
  float intensity;
  float color[3];
  float radius;
  float range;
  float cos_inner;
  float cos_outer;
  uint32_t attenuation_mode;
};
static_assert(sizeof(GpuLight) == 64, "GpuLight must be 64 bytes");

struct alignas(16) GpuSceneGlobals {
  float ambient_color[3];
  float ambient_intensity;
  float sky_zenith[3];
  uint32_t env_enabled;
  float sky_horizon[3];
  uint32_t light_count;
  float sky_ground[3];
  uint32_t max_surface_index;
  uint32_t instance_count;
  uint32_t material_count;
  uint32_t direct_samples;
  uint32_t indirect_samples;
  uint32_t seed_salt;
  uint32_t flags;
  uint32_t max_diffuse_bounces;  // 0 = follow max_surface_index
  uint32_t pad1;
};
static_assert(sizeof(GpuSceneGlobals) == 96, "GpuSceneGlobals must be 96 bytes");

struct alignas(16) GpuCameraView {
  float world_from_camera[16];
  float camera_from_world[16];
  float clip_from_world[16];
  float prev_clip_from_world[16];
  uint32_t width;
  uint32_t height;
  uint32_t view_index;
  uint32_t frame_index;
  float fx;
  float fy;
  float cx;
  float cy;
  float skew;
  float near_plane;
  float far_plane;
  float jitter_x;
  float jitter_y;
  uint32_t has_response_lut;
  uint32_t flags;
  uint32_t pad0;
};
static_assert(sizeof(GpuCameraView) == 320, "GpuCameraView must be 320 bytes");

struct alignas(16) GpuTonemapParams {
  float wb_row0[4];  // 3x3 Planckian/Duv white-balance matrix rows (xyz) + exposure in row0.w
  float wb_row1[4];  // row1.w = brightness
  float wb_row2[4];  // row2.w = contrast
  float saturation;
  float vignette;
  uint32_t method;
  uint32_t active;
  uint32_t width;
  uint32_t height;
  uint32_t has_response_lut;
  uint32_t pad0;
};
static_assert(sizeof(GpuTonemapParams) == 80, "GpuTonemapParams must be 80 bytes");

// Compute 3x3 chromatic adaptation white-balance matrix (Bradford / Planckian locus with Duv tint)
void compute_white_balance_matrix(float temperature_kelvin, float tint_duv, float out_rows[3][3]);

}  // namespace simoptica
