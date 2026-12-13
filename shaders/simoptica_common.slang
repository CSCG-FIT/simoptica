// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

// Shared GPU ABI structs, RNG, octahedral packing, 20B CompactMaterial, GGX PBR, and Tonemapping.

static const float kPi = 3.14159265358979323846f;
static const float kInvPi = 0.31830988618379067154f;
static const float kRayBias = 2.0e-5f;  // 20 um bias for G-buffer depth-reconstructed origins

// Adaptive floating-point ray origin offset (Wachter & Binder, Ray Tracing Gems Ch. 6).
// Scales with float32 ULP at p (~0.24 um at 0.04 m, ~7.6 um at 1 m), preventing self-intersection
// without the ~40 um blind zone that tunnels through resting contacts.
float3 offset_ray(float3 p, float3 n) {
  static const float kOrigin = 1.0f / 32.0f;
  static const float kFloatScale = 1.0f / 4194304.0f;
  static const float kIntScale = 64.0f;

  int3 of_i = int3(int(kIntScale * n.x), int(kIntScale * n.y), int(kIntScale * n.z));
  float3 p_i = float3(
      asfloat(asint(p.x) + ((p.x < 0.0f) ? -of_i.x : of_i.x)),
      asfloat(asint(p.y) + ((p.y < 0.0f) ? -of_i.y : of_i.y)),
      asfloat(asint(p.z) + ((p.z < 0.0f) ? -of_i.z : of_i.z)));

  return float3(
      abs(p.x) < kOrigin ? p.x + kFloatScale * n.x : p_i.x,
      abs(p.y) < kOrigin ? p.y + kFloatScale * n.y : p_i.y,
      abs(p.z) < kOrigin ? p.z + kFloatScale * n.z : p_i.z);
}

// Small pre-crossing backstep along -refr_d for non-opaque transmission exits so coplanar/touching
// surfaces (0..40 um contact clearance) are never skipped while self-hits are filtered by (inst, prim).
float transmission_backstep(float3 p) {
  float m = max(abs(p.x), max(abs(p.y), abs(p.z)));
  return max(1.0e-6f, 2.0e-6f * m);
}

struct GpuVertex {
  float px, py, pz, u;
  float nx, ny, nz, v;
};

struct GpuMaterial {
  float4 base_color;
  float3 emissive;
  float roughness;

  float metallic;
  float ior;
  float transmission;
  float alpha_cutoff;

  float3 specular_color;
  float specular_factor;

  float3 attenuation_color;
  float attenuation_distance;

  float clearcoat_factor;
  float clearcoat_roughness;
  float normal_scale;
  uint flags;  // bits 0..1: alpha_mode, bit 2: double_sided, bits 8..15: max_surface_index

  int base_color_tex;
  int normal_tex;
  int mr_tex;
  int emissive_tex;

  int transmission_tex;
  int clearcoat_tex;
  int clearcoat_rough_tex;
  int occlusion_tex;

  float4 uv_row0;  // (m00, m01, tx, m10)
  float4 uv_row1;  // (m11, ty, occlusion_strength, pad0)
};

struct GpuInstance {
  float4x4 model;
  float4 inv_trans_col0;
  float4 inv_trans_col1;
  float4 inv_trans_col2;
  uint64_t vertex_bda;
  uint64_t prev_vertex_bda;
  uint64_t index_bda;
  uint material_index;
  uint mesh_slot;
  uint triangle_count;
  uint flags;  // bit 0: visible, bit 1: has_prev_verts
  uint pad0;
  uint pad1;
};

struct GpuInstancePrev {
  float4x4 prev_model;
  uint valid_motion;
  uint has_prev_verts;
  uint pad0;
  uint pad1;
};

struct GpuLight {
  float3 position;
  uint type;  // 0=Directional, 1=Point/Sphere, 2=Spot/Disk
  float3 direction;
  float intensity;
  float3 color;
  float radius;
  float range;
  float cos_inner;
  float cos_outer;
  uint attenuation_mode;  // 0=none, 1=linear range, 2=1/(1+d^2), 3=physical 1/(d^2+0.01)
};

struct GpuSceneGlobals {
  float3 ambient_color;
  float ambient_intensity;
  float3 sky_zenith;
  uint env_enabled;
  float3 sky_horizon;
  uint light_count;
  float3 sky_ground;
  uint max_surface_index;
  uint instance_count;
  uint material_count;
  uint direct_samples;
  uint indirect_samples;
  uint seed_salt;
  uint flags;
  uint max_diffuse_bounces;  // 0 = follow max_surface_index
  uint pad1;
};

struct GpuCameraView {
  float4x4 world_from_camera;
  float4x4 camera_from_world;
  float4x4 clip_from_world;
  float4x4 prev_clip_from_world;
  uint width;
  uint height;
  uint view_index;
  uint frame_index;
  float fx;
  float fy;
  float cx;
  float cy;
  float skew;
  float near_plane;
  float far_plane;
  float jitter_x;
  float jitter_y;
  uint has_response_lut;
  uint flags;
  uint pad0;
};

struct GpuTonemapParams {
  float4 wb_row0;  // xyz = row 0, w = exposure
  float4 wb_row1;  // xyz = row 1, w = brightness
  float4 wb_row2;  // xyz = row 2, w = contrast
  float saturation;
  float vignette;
  uint method;
  uint active;
  uint width;
  uint height;
  uint has_response_lut;
  uint pad0;
};

// ---------------------------------------------------------------------------
// Shared Descriptor Bindings (Set 0: Scene, Set 1: Per-View)
// ---------------------------------------------------------------------------
[[vk::binding(0, 0)]] RaytracingAccelerationStructure g_tlas;
[[vk::binding(1, 0)]] StructuredBuffer<GpuInstance> g_instances;
[[vk::binding(2, 0)]] StructuredBuffer<GpuMaterial> g_materials;
[[vk::binding(3, 0)]] StructuredBuffer<GpuLight> g_lights;
[[vk::binding(4, 0)]] ConstantBuffer<GpuSceneGlobals> g_globals;
[[vk::binding(5, 0)]] Sampler2D g_textures[512];

[[vk::binding(0, 1)]] ConstantBuffer<GpuCameraView> u_cam;
[[vk::binding(1, 1)]] StructuredBuffer<GpuInstancePrev> u_inst_prev;
[[vk::binding(2, 1)]] RWTexture2D<float4> u_radiance_hdr;
[[vk::binding(3, 1)]] RWTexture2D<float4> u_denoised_hdr;
[[vk::binding(4, 1)]] RWTexture2D<float4> u_diffuse_albedo;
[[vk::binding(5, 1)]] RWTexture2D<float4> u_specular_albedo;
[[vk::binding(6, 1)]] RWTexture2D<float4> u_normal_roughness;
[[vk::binding(7, 1)]] RWTexture2D<float>  u_depth;
[[vk::binding(8, 1)]] RWTexture2D<float2> u_motion;
[[vk::binding(9, 1)]] RWTexture2D<float>  u_spec_hit_dist;
[[vk::binding(10, 1)]] RWTexture2D<uint2> u_visibility;
[[vk::binding(11, 1)]] RWStructuredBuffer<uint> u_compact_material;
[[vk::binding(12, 1)]] RWStructuredBuffer<uint> u_exception_queue;
[[vk::binding(13, 1)]] RWTexture2D<float4> u_aov_material;
[[vk::binding(14, 1)]] RWTexture2D<float4> u_aov_irradiance;
[[vk::binding(15, 1)]] RWStructuredBuffer<uint> u_output_rgb8;
[[vk::binding(16, 1)]] StructuredBuffer<uint> u_response_lut;
[[vk::binding(17, 1)]] ConstantBuffer<GpuTonemapParams> u_tonemap;
[[vk::binding(18, 1)]] RWStructuredBuffer<uint> u_indirect_dispatch;
[[vk::binding(19, 1)]] RWTexture2D<float4> u_aov_base_color;

// ---------------------------------------------------------------------------
// PCG32 deterministic hash RNG
// ---------------------------------------------------------------------------
uint pcg_hash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

uint init_rng(uint2 px, uint frame_idx, uint salt) {
  return pcg_hash(px.x + pcg_hash(px.y + pcg_hash(frame_idx * 1664525u + salt)));
}

float rand_f32(inout uint state) {
  state = pcg_hash(state);
  return float(state >> 8u) * (1.0f / 16777216.0f);
}

// ---------------------------------------------------------------------------
// Orthonormal basis & Octahedral unit-vector encoding (16-bit x 2)
// ---------------------------------------------------------------------------
void build_onb(float3 n, out float3 t, out float3 b) {
  float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
  float a = -1.0f / (s + n.z);
  float bb = n.x * n.y * a;
  t = float3(1.0f + s * n.x * n.x * a, s * bb, -s * n.x);
  b = float3(bb, s + n.y * n.y * a, -n.y);
}

uint pack_oct_normal(float3 n) {
  float denom = abs(n.x) + abs(n.y) + abs(n.z);
  float2 p = n.xy / max(denom, 1e-8f);
  if (n.z < 0.0f) {
    float2 sgn = float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
    p = (1.0f - abs(p.yx)) * sgn;
  }
  uint ix = uint(clamp((p.x * 0.5f + 0.5f) * 65535.0f + 0.5f, 0.0f, 65535.0f));
  uint iy = uint(clamp((p.y * 0.5f + 0.5f) * 65535.0f + 0.5f, 0.0f, 65535.0f));
  return ix | (iy << 16u);
}

float3 unpack_oct_normal(uint packed) {
  float x = float(packed & 0xFFFFu) / 65535.0f * 2.0f - 1.0f;
  float y = float(packed >> 16u) / 65535.0f * 2.0f - 1.0f;
  float3 n = float3(x, y, 1.0f - abs(x) - abs(y));
  if (n.z < 0.0f) {
    float2 sgn = float2(n.x >= 0.0f ? 1.0f : -1.0f, n.y >= 0.0f ? 1.0f : -1.0f);
    n.xy = (1.0f - abs(n.yx)) * sgn;
  }
  return normalize(n);
}

// ---------------------------------------------------------------------------
// 20-byte CompactMaterial (5 x uint32, pure material only, Spec 4 §5.1)
// ---------------------------------------------------------------------------
static const uint kCompactFlagException = 1u << 0u;
static const uint kCompactFlagDoubleSided = 1u << 1u;
static const uint kCompactFlagSky = 1u << 2u;

struct CompactMat {
  float3 base_color;
  float roughness;
  float metallic;
  float specular_factor;
  float clearcoat_factor;
  float clearcoat_roughness;
  float3 shading_normal;
  float3 emissive;
  float ior;
  uint flags;
};

uint pack_unorm8(float v) {
  return uint(clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
}
float unpack_unorm8(uint v) {
  return float(v & 0xFFu) * (1.0f / 255.0f);
}

void write_compact_material(uint pixel_idx, CompactMat cm) {
  uint base = pixel_idx * 5u;
  uint w0 = pack_unorm8(cm.base_color.r) |
            (pack_unorm8(cm.base_color.g) << 8u) |
            (pack_unorm8(cm.base_color.b) << 16u) |
            ((cm.flags & 0xFFu) << 24u);
  uint w1 = pack_unorm8(cm.roughness) |
            (pack_unorm8(cm.metallic) << 8u) |
            (pack_unorm8(cm.specular_factor) << 16u) |
            (pack_unorm8(cm.clearcoat_factor) << 24u);
  uint w2 = pack_oct_normal(cm.shading_normal);
  uint em_r = f32tof16(cm.emissive.r);
  uint em_g = f32tof16(cm.emissive.g);
  uint w3 = (em_r & 0xFFFFu) | ((em_g & 0xFFFFu) << 16u);
  uint em_b = f32tof16(cm.emissive.b);
  uint ior8 = pack_unorm8((cm.ior - 1.0f) * 0.5f);
  uint cc_r8 = pack_unorm8(cm.clearcoat_roughness);
  uint w4 = (em_b & 0xFFFFu) | (ior8 << 16u) | (cc_r8 << 24u);

  u_compact_material[base + 0u] = w0;
  u_compact_material[base + 1u] = w1;
  u_compact_material[base + 2u] = w2;
  u_compact_material[base + 3u] = w3;
  u_compact_material[base + 4u] = w4;
}

CompactMat read_compact_material(uint pixel_idx) {
  uint base = pixel_idx * 5u;
  uint w0 = u_compact_material[base + 0u];
  uint w1 = u_compact_material[base + 1u];
  uint w2 = u_compact_material[base + 2u];
  uint w3 = u_compact_material[base + 3u];
  uint w4 = u_compact_material[base + 4u];

  CompactMat cm;
  cm.base_color = float3(unpack_unorm8(w0), unpack_unorm8(w0 >> 8u), unpack_unorm8(w0 >> 16u));
  cm.flags = (w0 >> 24u) & 0xFFu;
  cm.roughness = max(unpack_unorm8(w1), 0.02f);
  cm.metallic = unpack_unorm8(w1 >> 8u);
  cm.specular_factor = unpack_unorm8(w1 >> 16u);
  cm.clearcoat_factor = unpack_unorm8(w1 >> 24u);
  cm.shading_normal = unpack_oct_normal(w2);
  cm.emissive = float3(f16tof32(w3 & 0xFFFFu), f16tof32(w3 >> 16u), f16tof32(w4 & 0xFFFFu));
  cm.ior = 1.0f + unpack_unorm8(w4 >> 16u) * 2.0f;
  cm.clearcoat_roughness = max(unpack_unorm8(w4 >> 24u), 0.02f);
  return cm;
}

// ---------------------------------------------------------------------------
// Geometry BDA fetch & surface evaluation
// ---------------------------------------------------------------------------
struct SurfaceHit {
  float3 world_pos;
  float3 local_pos;
  float3 prev_world_pos;
  float3 geom_normal;
  float3 shading_normal;
  float2 uv;
  float3 base_color;
  float opacity;
  float roughness;
  float metallic;
  float3 emissive;
  float ior;
  float transmission;
  float specular_factor;
  float3 specular_color;
  float clearcoat_factor;
  float clearcoat_roughness;
  float3 attenuation_color;
  float attenuation_distance;
  uint alpha_mode;
  float alpha_cutoff;
  bool double_sided;
  bool front_face;
  uint max_surface_index;
};

float2 apply_uv_transform(GpuMaterial mat, float2 uv) {
  return float2(
      mat.uv_row0.x * uv.x + mat.uv_row0.y * uv.y + mat.uv_row0.z,
      mat.uv_row0.w * uv.x + mat.uv_row1.x * uv.y + mat.uv_row1.y);
}

float4 sample_tex_2d(int tex_idx, float2 uv, float2 duv_dx, float2 duv_dy, bool use_grad) {
  if (use_grad) {
    return g_textures[NonUniformResourceIndex(tex_idx)].SampleGrad(uv, duv_dx, duv_dy);
  }
  return g_textures[NonUniformResourceIndex(tex_idx)].SampleLevel(uv, 0.0f);
}

void compute_primary_uv_grads(float3 ray_o, float3 ray_d, float3 ray_dx, float3 ray_dy,
                              float3 wp0, float3 wp1, float3 wp2, float3 world_pos, float3 gn,
                              float2 uv0, float2 uv1, float2 uv2, GpuMaterial mat,
                              out float2 duv_dx, out float2 duv_dy) {
  duv_dx = float2(0.0f, 0.0f);
  duv_dy = float2(0.0f, 0.0f);
  float3 e1 = wp1 - wp0;
  float3 e2 = wp2 - wp0;
  float3 n_tri = cross(e1, e2);
  float area2 = dot(n_tri, n_tri);
  if (area2 <= 1e-20f) return;
  float inv_area2 = 1.0f / area2;

  float3 rel_hit = world_pos - ray_o;
  float t_hit = max(dot(rel_hit, ray_d), 1e-4f);
  float plane_num = dot(rel_hit, gn);

  float denom_x = dot(ray_dx, gn);
  float tx = (abs(denom_x) > 1e-4f) ? clamp(plane_num / denom_x, 0.25f * t_hit, 4.0f * t_hit) : t_hit;
  float3 dp_x = (ray_o + ray_dx * tx) - world_pos;

  float denom_y = dot(ray_dy, gn);
  float ty = (abs(denom_y) > 1e-4f) ? clamp(plane_num / denom_y, 0.25f * t_hit, 4.0f * t_hit) : t_hit;
  float3 dp_y = (ray_o + ray_dy * ty) - world_pos;

  float2 duv1 = uv1 - uv0;
  float2 duv2 = uv2 - uv0;

  float db1_x = dot(cross(dp_x, e2), n_tri) * inv_area2;
  float db2_x = dot(cross(e1, dp_x), n_tri) * inv_area2;
  float2 duv_raw_x = db1_x * duv1 + db2_x * duv2;

  float db1_y = dot(cross(dp_y, e2), n_tri) * inv_area2;
  float db2_y = dot(cross(e1, dp_y), n_tri) * inv_area2;
  float2 duv_raw_y = db1_y * duv1 + db2_y * duv2;

  duv_dx = float2(
      mat.uv_row0.x * duv_raw_x.x + mat.uv_row0.y * duv_raw_x.y,
      mat.uv_row0.w * duv_raw_x.x + mat.uv_row1.x * duv_raw_x.y);
  duv_dy = float2(
      mat.uv_row0.x * duv_raw_y.x + mat.uv_row0.y * duv_raw_y.y,
      mat.uv_row0.w * duv_raw_y.x + mat.uv_row1.x * duv_raw_y.y);
}

float3 evaluate_geom_normal(uint instance_idx, uint prim_idx, float3 ray_dir) {
  GpuInstance inst = g_instances[instance_idx];
  uint* idx_ptr = (uint*)inst.index_bda;
  GpuVertex* vtx_ptr = (GpuVertex*)inst.vertex_bda;
  GpuVertex v0 = vtx_ptr[idx_ptr[prim_idx * 3u + 0u]];
  GpuVertex v1 = vtx_ptr[idx_ptr[prim_idx * 3u + 1u]];
  GpuVertex v2 = vtx_ptr[idx_ptr[prim_idx * 3u + 2u]];
  float3 wp0 = mul(inst.model, float4(v0.px, v0.py, v0.pz, 1.0f)).xyz;
  float3 wp1 = mul(inst.model, float4(v1.px, v1.py, v1.pz, 1.0f)).xyz;
  float3 wp2 = mul(inst.model, float4(v2.px, v2.py, v2.pz, 1.0f)).xyz;
  float3 gn = cross(wp1 - wp0, wp2 - wp0);
  float gn_len = length(gn);
  gn = (gn_len > 1e-12f) ? (gn / gn_len) : float3(0.0f, 1.0f, 0.0f);
  if (dot(gn, -ray_dir) < 0.0f) gn = -gn;
  return gn;
}

SurfaceHit evaluate_surface_ex(uint instance_idx, uint prim_idx, float2 bary, float3 ray_dir,
                               bool use_grad, float3 ray_o, float3 ray_dx, float3 ray_dy) {
  GpuInstance inst = g_instances[instance_idx];
  GpuMaterial mat = g_materials[inst.material_index];

  uint* idx_ptr = (uint*)inst.index_bda;
  GpuVertex* vtx_ptr = (GpuVertex*)inst.vertex_bda;
  uint i0 = idx_ptr[prim_idx * 3u + 0u];
  uint i1 = idx_ptr[prim_idx * 3u + 1u];
  uint i2 = idx_ptr[prim_idx * 3u + 2u];
  GpuVertex v0 = vtx_ptr[i0];
  GpuVertex v1 = vtx_ptr[i1];
  GpuVertex v2 = vtx_ptr[i2];

  float w0 = 1.0f - bary.x - bary.y;
  float w1 = bary.x;
  float w2 = bary.y;

  float3 lp0 = float3(v0.px, v0.py, v0.pz);
  float3 lp1 = float3(v1.px, v1.py, v1.pz);
  float3 lp2 = float3(v2.px, v2.py, v2.pz);
  float3 local_pos = lp0 * w0 + lp1 * w1 + lp2 * w2;

  float3 ln0 = float3(v0.nx, v0.ny, v0.nz);
  float3 ln1 = float3(v1.nx, v1.ny, v1.nz);
  float3 ln2 = float3(v2.nx, v2.ny, v2.nz);
  float3 local_n_raw = ln0 * w0 + ln1 * w1 + ln2 * w2;
  float local_n_len = length(local_n_raw);

  float2 uv0 = float2(v0.u, v0.v);
  float2 uv1 = float2(v1.u, v1.v);
  float2 uv2 = float2(v2.u, v2.v);
  float2 uv_raw = uv0 * w0 + uv1 * w1 + uv2 * w2;
  float2 uv = apply_uv_transform(mat, uv_raw);

  float3 wp0 = mul(inst.model, float4(lp0, 1.0f)).xyz;
  float3 wp1 = mul(inst.model, float4(lp1, 1.0f)).xyz;
  float3 wp2 = mul(inst.model, float4(lp2, 1.0f)).xyz;
  float3 world_pos = mul(inst.model, float4(local_pos, 1.0f)).xyz;

  float3 gn = cross(wp1 - wp0, wp2 - wp0);
  float gn_len = length(gn);
  gn = (gn_len > 1e-12f) ? (gn / gn_len) : float3(0.0f, 1.0f, 0.0f);

  float2 duv_dx = float2(0.0f, 0.0f);
  float2 duv_dy = float2(0.0f, 0.0f);
  if (use_grad) {
    compute_primary_uv_grads(
        ray_o, ray_dir, ray_dx, ray_dy, wp0, wp1, wp2, world_pos, gn, uv0, uv1, uv2, mat, duv_dx, duv_dy);
  }

  // Per glTF 2.0 sec 3.7.2.1, missing vertex normals (encoded as zero vector) use flat geometric normal gn.
  float3 sn = gn;
  if (local_n_len > 1e-8f) {
    float3 local_n = local_n_raw / local_n_len;
    sn = inst.inv_trans_col0.xyz * local_n.x +
         inst.inv_trans_col1.xyz * local_n.y +
         inst.inv_trans_col2.xyz * local_n.z;
    float sn_len = length(sn);
    sn = (sn_len > 1e-8f) ? (sn / sn_len) : gn;
  }

  // Normal mapping via analytic triangle tangent frame (with degeneracy/collinearity guards)
  if (mat.normal_tex >= 0 && mat.normal_tex < 512) {
    float3 e1 = wp1 - wp0;
    float3 e2 = wp2 - wp0;
    float2 duv1 = uv1 - uv0;
    float2 duv2 = uv2 - uv0;
    float det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(det) > 1e-10f) {
      float inv_det = 1.0f / det;
      float3 T_raw = (e1 * duv2.y - e2 * duv1.y) * inv_det;
      float3 T_ortho = T_raw - sn * dot(sn, T_raw);
      float T_len = length(T_ortho);
      if (T_len > 1e-6f) {
        float3 T = T_ortho / T_len;
        float3 B = cross(sn, T) * (det < 0.0f ? -1.0f : 1.0f);
        float3 nmap = sample_tex_2d(mat.normal_tex, uv, duv_dx, duv_dy, use_grad).xyz * 2.0f - 1.0f;
        nmap.xy *= mat.normal_scale;
        float3 n_pert = T * nmap.x + B * nmap.y + sn * nmap.z;
        float np_len = length(n_pert);
        if (np_len > 1e-6f) {
          sn = n_pert / np_len;
        }
      }
    }
  }

  bool front_face = (dot(gn, -ray_dir) >= 0.0f);
  if (!front_face) {
    gn = -gn;
    sn = -sn;
  }
  // Ensure shading normal lies in same hemisphere as geometric normal
  if (dot(sn, gn) < 0.0f) {
    sn = normalize(sn - gn * (dot(sn, gn) - 0.01f));
  }

  // Previous frame world position for motion vectors
  float3 prev_local = local_pos;
  if ((inst.flags & 2u) != 0u && inst.prev_vertex_bda != 0ull) {
    GpuVertex* pv_ptr = (GpuVertex*)inst.prev_vertex_bda;
    GpuVertex pv0 = pv_ptr[i0];
    GpuVertex pv1 = pv_ptr[i1];
    GpuVertex pv2 = pv_ptr[i2];
    prev_local = float3(pv0.px, pv0.py, pv0.pz) * w0 +
                 float3(pv1.px, pv1.py, pv1.pz) * w1 +
                 float3(pv2.px, pv2.py, pv2.pz) * w2;
  }

  float4 bc = mat.base_color;
  if (mat.base_color_tex >= 0 && mat.base_color_tex < 512) {
    bc *= sample_tex_2d(mat.base_color_tex, uv, duv_dx, duv_dy, use_grad);
  }
  float rough = mat.roughness;
  float metal = mat.metallic;
  if (mat.mr_tex >= 0 && mat.mr_tex < 512) {
    float4 mr = sample_tex_2d(mat.mr_tex, uv, duv_dx, duv_dy, use_grad);
    rough *= mr.g;
    metal *= mr.b;
  }
  float3 em = mat.emissive;
  if (mat.emissive_tex >= 0 && mat.emissive_tex < 512) {
    em *= sample_tex_2d(mat.emissive_tex, uv, duv_dx, duv_dy, use_grad).rgb;
  }
  float trans = mat.transmission;
  if (mat.transmission_tex >= 0 && mat.transmission_tex < 512) {
    trans *= sample_tex_2d(mat.transmission_tex, uv, duv_dx, duv_dy, use_grad).r;
  }
  float cc = mat.clearcoat_factor;
  if (mat.clearcoat_tex >= 0 && mat.clearcoat_tex < 512) {
    cc *= sample_tex_2d(mat.clearcoat_tex, uv, duv_dx, duv_dy, use_grad).r;
  }
  float cc_r = mat.clearcoat_roughness;
  if (mat.clearcoat_rough_tex >= 0 && mat.clearcoat_rough_tex < 512) {
    cc_r *= sample_tex_2d(mat.clearcoat_rough_tex, uv, duv_dx, duv_dy, use_grad).g;
  }

  SurfaceHit hit;
  hit.world_pos = world_pos;
  hit.local_pos = local_pos;
  hit.prev_world_pos = prev_local;  // caller selects prev_local vs local_pos per camera's has_prev_verts
  hit.geom_normal = gn;
  hit.shading_normal = sn;
  hit.uv = uv;
  hit.base_color = clamp(bc.rgb, 0.0f, 1.0f);
  hit.opacity = bc.a;
  hit.roughness = clamp(rough, 0.02f, 1.0f);
  hit.metallic = clamp(metal, 0.0f, 1.0f);
  hit.emissive = em;
  hit.ior = mat.ior;
  hit.transmission = clamp(trans, 0.0f, 1.0f);
  hit.specular_factor = mat.specular_factor;
  hit.specular_color = mat.specular_color;
  hit.clearcoat_factor = clamp(cc, 0.0f, 1.0f);
  hit.clearcoat_roughness = clamp(cc_r, 0.02f, 1.0f);
  hit.attenuation_color = mat.attenuation_color;
  hit.attenuation_distance = mat.attenuation_distance;
  hit.alpha_mode = mat.flags & 0x3u;
  hit.alpha_cutoff = mat.alpha_cutoff;
  hit.double_sided = ((mat.flags & 4u) != 0u);
  hit.front_face = front_face;
  hit.max_surface_index = max(1u, (mat.flags >> 8u) & 0xFFu);
  return hit;
}

SurfaceHit evaluate_surface(uint instance_idx, uint prim_idx, float2 bary, float3 ray_dir) {
  return evaluate_surface_ex(
      instance_idx, prim_idx, bary, ray_dir, false, float3(0.0f), float3(0.0f), float3(0.0f));
}

// ---------------------------------------------------------------------------
// Calibrated Pinhole Camera Ray (exact inverse of build_pinhole_projection with OpenCV skew)
// OpenCV camera axes: x_cv = Xc, y_cv = -Yc, z_cv = -Zc
// Forward projection:
//   x = fx * (Xc / -Zc) - skew * (Yc / -Zc) + cx
//   y = -fy * (Yc / -Zc) + cy
// Exact inverse:
//   ny = (cy - y) / fy   (= Yc / -Zc)
//   nx = (x - cx + skew * ny) / fx (= Xc / -Zc)
void generate_camera_ray(uint2 px, float2 jitter, out float3 origin, out float3 dir) {
  float x = float(px.x) + 0.5f + jitter.x;
  float y = float(px.y) + 0.5f + jitter.y;
  float ny = (u_cam.cy - y) / u_cam.fy;
  float nx = (x - u_cam.cx + u_cam.skew * ny) / u_cam.fx;
  float3 local_dir = normalize(float3(nx, ny, -1.0f));
  origin = mul(u_cam.world_from_camera, float4(0.0f, 0.0f, 0.0f, 1.0f)).xyz;
  dir = normalize(mul(u_cam.world_from_camera, float4(local_dir, 0.0f)).xyz);
}

// ---------------------------------------------------------------------------
// RayQuery helpers (full traversal for closest hit; opaque-only early-out for shadows)
// ---------------------------------------------------------------------------
bool check_alpha_mask_hit(uint instance_idx, uint prim_idx, float2 bary) {
  GpuInstance inst = g_instances[instance_idx];
  GpuMaterial mat = g_materials[inst.material_index];
  uint alpha_mode = mat.flags & 0x3u;
  if (alpha_mode != 1u) return true;  // Opaque or Blend commits
  float alpha = mat.base_color.a;
  if (mat.base_color_tex >= 0 && mat.base_color_tex < 512) {
    uint* idx_ptr = (uint*)inst.index_bda;
    GpuVertex* vtx_ptr = (GpuVertex*)inst.vertex_bda;
    GpuVertex v0 = vtx_ptr[idx_ptr[prim_idx * 3u + 0u]];
    GpuVertex v1 = vtx_ptr[idx_ptr[prim_idx * 3u + 1u]];
    GpuVertex v2 = vtx_ptr[idx_ptr[prim_idx * 3u + 2u]];
    float w0 = 1.0f - bary.x - bary.y;
    float2 uv = apply_uv_transform(
        mat, float2(v0.u, v0.v) * w0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y);
    alpha *= g_textures[NonUniformResourceIndex(mat.base_color_tex)].SampleLevel(uv, 0.0f).a;
  }
  return alpha >= mat.alpha_cutoff;
}

struct RayHit {
  bool hit;
  float t;
  uint instance_idx;
  uint prim_idx;
  float2 bary;
};

RayHit trace_closest_skip(float3 origin, float3 dir, float tmin, float tmax,
                          uint skip_inst, uint skip_prim, float skip_tmax) {
  RayDesc ray;
  ray.Origin = origin;
  ray.Direction = dir;
  ray.TMin = tmin;
  ray.TMax = tmax;

  RayQuery<RAY_FLAG_NONE> q;
  q.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0xFF, ray);
  while (q.Proceed()) {
    if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
      uint cand_inst = q.CandidateInstanceID();
      uint cand_prim = q.CandidatePrimitiveIndex();
      if (cand_inst == skip_inst && (cand_prim == skip_prim || q.CandidateTriangleRayT() < skip_tmax)) {
        continue;
      }
      if (check_alpha_mask_hit(cand_inst, cand_prim, q.CandidateTriangleBarycentrics())) {
        q.CommitNonOpaqueTriangleHit();
      }
    }
  }

  RayHit rh;
  rh.hit = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT);
  if (rh.hit) {
    rh.t = q.CommittedRayT();
    rh.instance_idx = q.CommittedInstanceID();
    rh.prim_idx = q.CommittedPrimitiveIndex();
    rh.bary = q.CommittedTriangleBarycentrics();
  } else {
    rh.t = tmax;
    rh.instance_idx = 0xFFFFFFFFu;
    rh.prim_idx = 0u;
    rh.bary = float2(0.0f, 0.0f);
  }
  return rh;
}

RayHit trace_closest(float3 origin, float3 dir, float tmin, float tmax) {
  return trace_closest_skip(origin, dir, tmin, tmax, 0xFFFFFFFFu, 0u, 0.0f);
}

// Shadow visibility (0 = occluded, 1 = visible; supports alpha cutout, BLEND opacity, and textured transmission)
float3 trace_shadow_transmittance(float3 origin, float3 dir, float tmin, float tmax) {
  RayDesc ray;
  ray.Origin = origin;
  ray.Direction = dir;
  ray.TMin = tmin;
  ray.TMax = tmax;

  float3 throughput = float3(1.0f, 1.0f, 1.0f);
  RayQuery<RAY_FLAG_NONE> q;
  q.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0xFF, ray);
  while (q.Proceed()) {
    if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
      uint iid = q.CandidateInstanceID();
      uint pid = q.CandidatePrimitiveIndex();
      float2 bary = q.CandidateTriangleBarycentrics();
      GpuInstance inst = g_instances[iid];
      GpuMaterial mat = g_materials[inst.material_index];
      uint alpha_mode = mat.flags & 0x3u;

      float2 uv = float2(0.0f, 0.0f);
      if (mat.base_color_tex >= 0 || mat.transmission_tex >= 0 || mat.mr_tex >= 0) {
        uint* idx_ptr = (uint*)inst.index_bda;
        GpuVertex* vtx_ptr = (GpuVertex*)inst.vertex_bda;
        GpuVertex v0 = vtx_ptr[idx_ptr[pid * 3u + 0u]];
        GpuVertex v1 = vtx_ptr[idx_ptr[pid * 3u + 1u]];
        GpuVertex v2 = vtx_ptr[idx_ptr[pid * 3u + 2u]];
        float w0 = 1.0f - bary.x - bary.y;
        uv = apply_uv_transform(
            mat, float2(v0.u, v0.v) * w0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y);
      }

      float4 bc = mat.base_color;
      if (mat.base_color_tex >= 0 && mat.base_color_tex < 512) {
        bc *= g_textures[NonUniformResourceIndex(mat.base_color_tex)].SampleLevel(uv, 0.0f);
      }
      if (alpha_mode == 1u && bc.a < mat.alpha_cutoff) {
        continue;
      }

      float trans = mat.transmission;
      if (mat.transmission_tex >= 0 && mat.transmission_tex < 512) {
        trans *= g_textures[NonUniformResourceIndex(mat.transmission_tex)].SampleLevel(uv, 0.0f).r;
      }
      float metal = mat.metallic;
      if (mat.mr_tex >= 0 && mat.mr_tex < 512) {
        metal *= g_textures[NonUniformResourceIndex(mat.mr_tex)].SampleLevel(uv, 0.0f).b;
      }
      float eff_trans = clamp(trans, 0.0f, 1.0f) * (1.0f - clamp(metal, 0.0f, 1.0f));

      if (alpha_mode == 2u && bc.a <= 1e-4f) {
        continue;  // Zero-coverage BLEND surface is completely invisible
      }

      float3 surf_t = (eff_trans > 0.001f) ? (bc.rgb * eff_trans) : float3(0.0f, 0.0f, 0.0f);
      if (alpha_mode == 2u && bc.a < 0.999f) {
        throughput *= lerp(float3(1.0f, 1.0f, 1.0f), surf_t, bc.a);
      } else {
        throughput *= surf_t;
      }

      if (max(throughput.r, max(throughput.g, throughput.b)) < 0.005f) {
        throughput = float3(0.0f, 0.0f, 0.0f);
        q.CommitNonOpaqueTriangleHit();
        q.Abort();
      }
    }
  }
  if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
    return float3(0.0f, 0.0f, 0.0f);
  }
  return throughput;
}

// ---------------------------------------------------------------------------
// glTF 2.0 Metallic-Roughness GGX BRDF + Clearcoat + Sampling
// ---------------------------------------------------------------------------
float3 f0_from_material(float3 base_color, float metallic, float ior, float spec_factor, float3 spec_color) {
  float f = (ior - 1.0f) / (ior + 1.0f);
  float3 dielectric_f0 = min(float3(f * f) * spec_color, float3(1.0f)) * spec_factor;
  return lerp(dielectric_f0, base_color, metallic);
}

float3 fresnel_schlick_f90(float cos_theta, float3 f0, float3 f90) {
  float x = clamp(1.0f - cos_theta, 0.0f, 1.0f);
  float x2 = x * x;
  return f0 + (f90 - f0) * (x2 * x2 * x);
}

float3 fresnel_schlick(float cos_theta, float3 f0) {
  return fresnel_schlick_f90(cos_theta, f0, float3(1.0f, 1.0f, 1.0f));
}

// NVIDIA DLSS-RR directional specular albedo guide approximation (Lazarov 2013 / Karis 2014).
float3 env_brdf_approx(float3 f0, float roughness, float ndotv) {
  const float4 c0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
  const float4 c1 = float4(1.0f, 0.0425f, 1.04f, -0.04f);
  float4 r = roughness * c0 + c1;
  float a004 = min(r.x * r.x, exp2(-9.28f * clamp(ndotv, 0.0f, 1.0f))) * r.x + r.y;
  float2 ab = float2(-1.04f, 1.04f) * a004 + r.zw;
  float f90 = clamp(max(f0.r, max(f0.g, f0.b)) * 50.0f, 0.0f, 1.0f);
  return clamp(f0 * ab.x + ab.y * f90, 0.0f, 1.0f);
}

float d_ggx(float ndoth, float alpha) {
  float a2 = alpha * alpha;
  float nh2 = ndoth * ndoth;
  float d = (1.0f - nh2) + a2 * nh2;
  return a2 / max(kPi * d * d, 1e-18f);
}

float v_smith_ggx(float ndotv, float ndotl, float alpha) {
  float a2 = alpha * alpha;
  float gv = ndotl * sqrt(ndotv * ndotv * (1.0f - a2) + a2);
  float gl = ndotv * sqrt(ndotl * ndotl * (1.0f - a2) + a2);
  return 0.5f / max(gv + gl, 1e-8f);
}

float3 eval_pbr_brdf(float3 N, float3 V, float3 L,
                     float3 base_color, float roughness, float metallic,
                     float ior, float spec_factor, float3 spec_color,
                     float clearcoat_factor, float clearcoat_roughness,
                     float transmission = 0.0f) {
  float ndotl = dot(N, L);
  float ndotv = dot(N, V);
  if (ndotl <= 0.0f || ndotv <= 0.0f) return float3(0.0f);

  float3 H = normalize(V + L);
  float ndoth = max(dot(N, H), 0.0f);
  float vdoth = max(dot(V, H), 0.0f);

  float alpha = max(roughness * roughness, 0.002f);
  float3 f0_diel = f0_from_material(base_color, 0.0f, ior, spec_factor, spec_color);
  float3 f90_diel = float3(clamp(spec_factor, 0.0f, 1.0f));
  float3 f0 = lerp(f0_diel, base_color, metallic);
  float3 f90 = lerp(f90_diel, float3(1.0f, 1.0f, 1.0f), metallic);
  float3 F_spec = fresnel_schlick_f90(vdoth, f0, f90);
  float3 F_diel = fresnel_schlick_f90(vdoth, f0_diel, f90_diel);
  float D = d_ggx(ndoth, alpha);
  float Vis = v_smith_ggx(ndotv, ndotl, alpha);

  float3 spec = F_spec * (D * Vis);
  float max_f_diel = max(F_diel.r, max(F_diel.g, F_diel.b));
  float kd = (1.0f - max_f_diel) * (1.0f - metallic) * (1.0f - clamp(transmission, 0.0f, 1.0f));
  float3 diff = kd * base_color * kInvPi;
  float3 brdf = diff + spec;

  if (clearcoat_factor > 0.0f) {
    float cc_alpha = max(clearcoat_roughness * clearcoat_roughness, 0.002f);
    float3 Fc = fresnel_schlick(vdoth, float3(0.04f)) * clearcoat_factor;
    float Dc = d_ggx(ndoth, cc_alpha);
    float Vc = v_smith_ggx(ndotv, ndotl, cc_alpha);
    brdf = brdf * (1.0f - Fc) + Fc * (Dc * Vc);
  }
  return brdf;
}

float3 sample_cosine_hemisphere(float3 N, float u1, float u2) {
  float r = sqrt(u1);
  float phi = 2.0f * kPi * u2;
  float x = r * cos(phi);
  float y = r * sin(phi);
  float z = sqrt(max(0.0f, 1.0f - u1));
  float3 T, B;
  build_onb(N, T, B);
  return normalize(T * x + B * y + N * z);
}

float3 sample_ggx_half_vector(float3 N, float alpha, float u1, float u2) {
  float a2 = alpha * alpha;
  float phi = 2.0f * kPi * u2;
  float cos_theta = sqrt(max(0.0f, (1.0f - u1) / (1.0f + (a2 - 1.0f) * u1)));
  float sin_theta = sqrt(max(0.0f, 1.0f - cos_theta * cos_theta));
  float3 T, B;
  build_onb(N, T, B);
  return normalize(T * (sin_theta * cos(phi)) + B * (sin_theta * sin(phi)) + N * cos_theta);
}

// Heitz (2018) GGX VNDF importance sampler: strictly visible microfacets (dot(H, V) >= 0)
// with bounded estimator weight G2 / G1 <= 1 at all view angles including grazing incidence.
float3 sample_ggx_vndf(float3 N, float3 V, float alpha, float u1, float u2) {
  float3 T, B;
  build_onb(N, T, B);
  float3 Ve = float3(dot(V, T), dot(V, B), max(dot(V, N), 1e-4f));
  float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, Ve.z));
  float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
  float3 T1 = (lensq > 1e-12f) ? (float3(-Vh.y, Vh.x, 0.0f) * rsqrt(lensq)) : float3(1.0f, 0.0f, 0.0f);
  float3 T2 = cross(Vh, T1);

  float r = sqrt(clamp(u1, 0.0f, 1.0f));
  float phi = 2.0f * kPi * u2;
  float t1 = r * cos(phi);
  float t2 = r * sin(phi);
  float s = 0.5f * (1.0f + Vh.z);
  t2 = (1.0f - s) * sqrt(max(0.0f, 1.0f - t1 * t1)) + s * t2;

  float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0f, 1.0f - t1 * t1 - t2 * t2)) * Vh;
  float3 Ne = normalize(float3(alpha * Nh.x, alpha * Nh.y, max(0.0f, Nh.z)));
  return normalize(T * Ne.x + B * Ne.y + N * Ne.z);
}

// Exact height-correlated Smith GGX VNDF weight G2(V, L) / G1(V) in (0, 1].
float ggx_vndf_weight(float ndotv, float ndotl, float alpha) {
  float a2 = alpha * alpha;
  float lv = sqrt(ndotv * ndotv * (1.0f - a2) + a2);
  float ll = sqrt(ndotl * ndotl * (1.0f - a2) + a2);
  float denom = max(ndotl * lv + ndotv * ll, 1e-8f);
  return clamp((ndotl * (ndotv + lv)) / denom, 0.0f, 1.0f);
}

// Unified energy-conserving glTF 2.0 opaque layered PBR continuation sampler
// (clearcoat + base GGX VNDF + diffuse) coupled via directional hemispherical reflectance E(V)
// so total directional albedo stays strictly <= 1.0 at all angles and bounce depths (white-furnace safe).
bool sample_opaque_pbr_lobe(float3 N, float3 N_geom, float3 V,
                            float3 base_color, float roughness, float metallic,
                            float ior, float spec_factor, float3 spec_color,
                            float clearcoat_factor, float clearcoat_roughness,
                            uint eff_max_diffuse_bounces, inout uint diffuse_bounces,
                            inout uint rng, out float3 next_dir, out float3 weight) {
  next_dir = float3(0.0f);
  weight = float3(0.0f);

  float ndotv = max(dot(N, V), 1e-4f);
  float3 f0_diel = f0_from_material(base_color, 0.0f, ior, spec_factor, spec_color);
  float3 f90_diel = float3(clamp(spec_factor, 0.0f, 1.0f));
  float3 f0 = lerp(f0_diel, base_color, metallic);
  float3 f90 = lerp(f90_diel, float3(1.0f, 1.0f, 1.0f), metallic);

  // Directional hemispherical reflectance of clearcoat and dielectric base specular layers
  // Bounded below by roughness-softened Schlick Fresnel so white-furnace albedo stays <= 1.0 at grazing angles.
  float e_coat = 0.0f;
  float p_coat = 0.0f;
  if (clearcoat_factor > 1e-4f) {
    float e_coat_env = env_brdf_approx(float3(0.04f), clearcoat_roughness, ndotv).r;
    float e_coat_sch = fresnel_schlick(lerp(ndotv, 0.5f, clearcoat_roughness * clearcoat_roughness), float3(0.04f)).r;
    e_coat = clamp(clearcoat_factor * max(e_coat_env, e_coat_sch), 0.0f, 0.98f);
    p_coat = clamp(e_coat, 0.05f, 0.90f);
  }
  float coat_trans = 1.0f - e_coat;

  float3 e_diel_env = env_brdf_approx(f0_diel, roughness, ndotv);
  float3 e_diel_sch = fresnel_schlick_f90(lerp(ndotv, 0.5f, roughness * roughness), f0_diel, f90_diel);
  float3 e_diel_rgb = max(e_diel_env, e_diel_sch);
  float e_diel = clamp(max(e_diel_rgb.r, max(e_diel_rgb.g, e_diel_rgb.b)), 0.0f, 0.98f);
  float3 e_spec_rgb = env_brdf_approx(f0, roughness, ndotv);
  float e_spec = clamp(max(e_spec_rgb.r, max(e_spec_rgb.g, e_spec_rgb.b)), 0.0f, 1.0f);
  float e_diff = (1.0f - e_diel) * (1.0f - metallic) * max(base_color.r, max(base_color.g, base_color.b));

  float p_base = 1.0f - p_coat;
  float base_spec_rel = (metallic > 0.999f)
                            ? 1.0f
                            : clamp(e_spec / max(e_spec + e_diff, 1e-4f), 0.05f, 0.95f);
  float p_spec = p_base * base_spec_rel;
  float p_diff = max(p_base - p_spec, 1e-4f);

  float u_lobe = rand_f32(rng);
  float u1 = rand_f32(rng);
  float u2 = rand_f32(rng);

  if (u_lobe < p_coat) {
    float cc_alpha = max(clearcoat_roughness * clearcoat_roughness, 0.002f);
    float3 H = sample_ggx_vndf(N, V, cc_alpha, u1, u2);
    next_dir = reflect(-V, H);
    float ndotl = dot(N, next_dir);
    if (ndotl <= 0.0f || dot(next_dir, N_geom) <= 0.0f) return false;
    float vdoth = max(dot(V, H), 1e-4f);
    float fc = clearcoat_factor * fresnel_schlick(vdoth, float3(0.04f)).r;
    float g_w = ggx_vndf_weight(ndotv, ndotl, cc_alpha);
    weight = min(float3(fc * g_w / max(p_coat, 1e-4f)), float3(20.0f));
    return true;
  }

  if (u_lobe < p_coat + p_spec) {
    float alpha = max(roughness * roughness, 0.002f);
    float3 H = sample_ggx_vndf(N, V, alpha, u1, u2);
    next_dir = reflect(-V, H);
    float ndotl = dot(N, next_dir);
    if (ndotl <= 0.0f || dot(next_dir, N_geom) <= 0.0f) return false;
    float vdoth = max(dot(V, H), 1e-4f);
    float3 F = fresnel_schlick_f90(vdoth, f0, f90);
    float g_w = ggx_vndf_weight(ndotv, ndotl, alpha);
    weight = min((coat_trans * F * g_w) / max(p_spec, 1e-4f), float3(20.0f));
    return true;
  }

  if (eff_max_diffuse_bounces > 0u && diffuse_bounces >= eff_max_diffuse_bounces) return false;
  ++diffuse_bounces;
  next_dir = sample_cosine_hemisphere(N, u1, u2);
  if (dot(next_dir, N_geom) <= 0.0f) return false;
  weight = coat_trans * (1.0f - e_diel) * (1.0f - metallic) * base_color / p_diff;
  return true;
}

float3 eval_environment(float3 dir) {
  if (g_globals.env_enabled == 0u) return float3(0.0f);
  float t = clamp(dir.y, -1.0f, 1.0f);
  if (t >= 0.0f) {
    return lerp(g_globals.sky_horizon, g_globals.sky_zenith, pow(t, 0.5f));
  }
  return lerp(g_globals.sky_horizon, g_globals.sky_ground, pow(-t, 0.5f));
}

// ---------------------------------------------------------------------------
// Direct Light Evaluation (Directional, Sphere/Point Area, Spot/Disk Area)
// ---------------------------------------------------------------------------
float3 evaluate_direct_lights(float3 P, float3 N_geom, float3 N_shade, float3 V,
                              float3 base_color, float roughness, float metallic,
                              float ior, float spec_factor, float3 spec_color,
                              float clearcoat_factor, float clearcoat_roughness,
                              inout uint rng, out float3 out_irradiance,
                              float transmission = 0.0f) {
  float3 total = float3(0.0f);
  out_irradiance = float3(0.0f);

  if (g_globals.ambient_intensity > 0.0f) {
    float3 amb = g_globals.ambient_color * g_globals.ambient_intensity;
    out_irradiance += amb;
    total += amb * base_color * (1.0f - metallic) * (1.0f - clamp(transmission, 0.0f, 1.0f)) * kInvPi;
  }

  uint n_lights = g_globals.light_count;
  for (uint li = 0; li < n_lights; ++li) {
    GpuLight light = g_lights[li];
    float3 L_shade;
    float3 L_shadow;
    float max_dist;
    float3 radiance = light.color * light.intensity;

    if (light.type == 0u) {
      // Directional light
      L_shade = normalize(-light.direction);
      L_shadow = L_shade;
      if (light.radius > 0.0f) {
        float3 T, B;
        build_onb(L_shade, T, B);
        float r = sqrt(rand_f32(rng)) * (light.radius * 0.5f);
        float phi = 2.0f * kPi * rand_f32(rng);
        L_shadow = normalize(L_shade + T * (r * cos(phi)) + B * (r * sin(phi)));
      }
      max_dist = 1.0e5f;
    } else {
      // Point/Sphere (type=1) or Spot/Disk (type=2)
      float3 to_center = light.position - P;
      float dist_center = length(to_center);
      if (dist_center < 1e-5f) continue;
      if (light.range > 0.0f && dist_center >= light.range) continue;

      L_shade = to_center / dist_center;
      float3 sample_pos = light.position;
      if (light.radius > 0.0f) {
        float3 disk_n = (light.type == 2u) ? normalize(light.direction) : (-L_shade);
        float3 T, B;
        build_onb(disk_n, T, B);
        float r = sqrt(rand_f32(rng)) * (light.radius * 0.5f);
        float phi = 2.0f * kPi * rand_f32(rng);
        sample_pos += T * (r * cos(phi)) + B * (r * sin(phi));
      }

      float3 to_sample = sample_pos - P;
      float dist = length(to_sample);
      if (dist < 1e-4f) continue;
      L_shadow = to_sample / dist;
      max_dist = max(dist - 1e-3f, 1e-4f);

      // Distance attenuation: 0=none, 1=linear range, 2=1/(1+d^2), 3=physical 1/(d^2+0.01)
      float att = 1.0f;
      if (light.attenuation_mode == 1u) {
        att = (light.range > 0.0f) ? clamp(1.0f - dist_center / light.range, 0.0f, 1.0f)
                                   : (1.0f / (1.0f + dist_center));
      } else if (light.attenuation_mode == 2u) {
        att = 1.0f / (1.0f + dist_center * dist_center);
      } else if (light.attenuation_mode == 3u) {
        att = 1.0f / (dist_center * dist_center + 0.01f);
      }

      // Spot cone angular falloff evaluated from light center (smoothstep in cos(theta))
      if (light.type == 2u) {
        float cos_theta = dot(-L_shade, normalize(light.direction));
        float t = clamp((cos_theta - light.cos_outer) / max(light.cos_inner - light.cos_outer, 1e-5f), 0.0f, 1.0f);
        att *= t * t * (3.0f - 2.0f * t);
      }
      radiance *= att;
    }

    // Evaluate BRDF & cosine term at the sampled area-light direction L_shadow so finite-radius
    // softbox/sphere lights produce physically broad specular reflections instead of point hotspots.
    float3 L_eval = L_shadow;
    float ndotl = dot(N_shade, L_eval);
    if (ndotl <= 0.0f || dot(N_geom, L_eval) <= 0.0f) continue;
    if (max(radiance.r, max(radiance.g, radiance.b)) < 1e-6f) continue;

    float3 shadow_origin = offset_ray(P, N_geom);
    float3 vis = trace_shadow_transmittance(shadow_origin, L_eval, 0.0f, max_dist);
    if (max(vis.r, max(vis.g, vis.b)) <= 0.0f) continue;

    float3 inc = radiance * vis * ndotl;
    out_irradiance += inc;
    float3 brdf = eval_pbr_brdf(
        N_shade, V, L_eval, base_color, roughness, metallic,
        ior, spec_factor, spec_color, clearcoat_factor, clearcoat_roughness, transmission);
    total += brdf * inc;
  }

  return total;
}

// ---------------------------------------------------------------------------
// Tonemapping & sRGB OETF (Clip / ACES / KhronosPBRNeutral / AgX)
// ---------------------------------------------------------------------------
float linear_to_srgb(float x) {
  float c = clamp(x, 0.0f, 1.0f);
  if (c <= 0.0031308f) return c * 12.92f;
  return 1.055f * pow(c, 1.0f / 2.4f) - 0.055f;
}

// ACES Filmic Tone Mapping Curve approximation by Krzysztof Narkowicz (2016, CC0 1.0).
// Source: https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/
float3 tonemap_aces(float3 x) {
  const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

// Adapted from Khronos PBR Neutral Tone Mapper (Copyright 2024 The Khronos Group Inc., Apache-2.0).
// Source: https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/pbrNeutral.glsl
// Modified for Slang with explicit [0, 1] output clamping.
float3 tonemap_khronos_pbr_neutral(float3 color) {
  const float start_compression = 0.8f - 0.04f;
  const float desaturation = 0.15f;
  float x = min(color.r, min(color.g, color.b));
  float offset = x < 0.08f ? x - 6.25f * x * x : 0.04f;
  color -= offset;
  float peak = max(color.r, max(color.g, color.b));
  if (peak < start_compression) return clamp(color, 0.0f, 1.0f);
  float d = 1.0f - start_compression;
  float new_peak = 1.0f - d * d / (peak + d - start_compression);
  color *= new_peak / peak;
  float g = 1.0f - 1.0f / (desaturation * (peak - new_peak) + 1.0f);
  return clamp(lerp(color, float3(new_peak), g), 0.0f, 1.0f);
}

// Adapted from Minimal AgX Implementation.
// Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch) — MIT License.
// Source: https://iolite-engine.com/blog_posts/minimal_agx_implementation
// Full MIT permission notice and disclaimer are preserved in NOTICE.
// Modified for Slang (inset, 6th-order contrast curve, outset, display linearization).
float3 tonemap_agx(float3 val) {
  val = max(val, float3(0.0f));
  float3x3 agx_mat = float3x3(
      0.842479062253094f, 0.0784335999999992f, 0.0792237451477643f,
      0.0423282422610123f, 0.878468636469772f, 0.0791661274605434f,
      0.0423756549057051f, 0.0784336f, 0.879142973793104f);
  float3x3 agx_mat_inv = float3x3(
       1.1968790051201735f, -0.0980208811401368f, -0.0990297440797205f,
      -0.0528968517574562f,  1.1519031299041728f, -0.0989611768448433f,
      -0.0529716355144438f, -0.0980434501171241f,  1.1510736726411609f);
  float3 v = mul(agx_mat, val);
  v = clamp((log2(max(v, 1e-6f)) - (-12.47393f)) / (4.026069f - (-12.47393f)), 0.0f, 1.0f);
  float3 v2 = v * v;
  float3 v4 = v2 * v2;
  v = 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v + 0.4298f * v2 + 0.1191f * v - 0.00232f;
  v = clamp(mul(agx_mat_inv, v), 0.0f, 1.0f);
  // Display linearization (gamma 2.2) so downstream linear_to_srgb produces standard AgX output.
  return pow(v, float3(2.2f));
}

float3 apply_tonemap_and_grade(float3 hdr, float2 uv) {
  if (u_tonemap.active == 0u) {
    return clamp(hdr, 0.0f, 1.0f);
  }
  // 1. White balance 3x3 + linear exposure
  float3 c = float3(
      dot(u_tonemap.wb_row0.xyz, hdr),
      dot(u_tonemap.wb_row1.xyz, hdr),
      dot(u_tonemap.wb_row2.xyz, hdr));
  c = max(c * u_tonemap.wb_row0.w, float3(0.0f));

  // 2. Tonemap operator
  if (u_tonemap.method == 1u) c = tonemap_aces(c);
  else if (u_tonemap.method == 3u) c = tonemap_khronos_pbr_neutral(c);
  else if (u_tonemap.method == 4u) c = tonemap_agx(c);
  else c = clamp(c, 0.0f, 1.0f);  // method 0 (Linear) or 2 (Clip)

  // 3. Brightness / Contrast / Saturation / Vignette
  c *= u_tonemap.wb_row1.w;  // brightness
  c = (c - 0.5f) * u_tonemap.wb_row2.w + 0.5f;  // contrast
  float luma = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
  c = lerp(float3(luma), c, u_tonemap.saturation);
  if (u_tonemap.vignette > 0.0f) {
    float2 d = uv - 0.5f;
    float vig = clamp(1.0f - dot(d, d) * u_tonemap.vignette * 2.0f, 0.0f, 1.0f);
    c *= vig;
  }
  return clamp(c, 0.0f, 1.0f);
}
