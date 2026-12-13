// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

// M0 end-to-end compute probe:
//  1) synthesize_guides: fills synthetic linear HDR + DLSS-RR guide buffers
//  2) pack_rgb8: applies linear -> sRGB OETF and packs 4 pixels into 3 x uint32

struct ProbePushConstants {
  uint width;
  uint height;
  uint view_index;
  uint frame_index;
};

[[vk::push_constant]] ConstantBuffer<ProbePushConstants> pc;

[[vk::binding(0, 0)]] RWTexture2D<float4> u_color_hdr;
[[vk::binding(1, 0)]] RWTexture2D<float4> u_denoised_hdr;
[[vk::binding(2, 0)]] RWTexture2D<float4> u_diffuse_albedo;
[[vk::binding(3, 0)]] RWTexture2D<float4> u_specular_albedo;
[[vk::binding(4, 0)]] RWTexture2D<float4> u_normal_roughness;
[[vk::binding(5, 0)]] RWTexture2D<float>  u_depth;
[[vk::binding(6, 0)]] RWTexture2D<float2> u_motion;
[[vk::binding(7, 0)]] RWTexture2D<float>  u_spec_hit_dist;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> u_output_rgb8;

float linear_to_srgb(float x) {
  float c = clamp(x, 0.0f, 1.0f);
  if (c <= 0.0031308f) return c * 12.92f;
  return 1.055f * pow(c, 1.0f / 2.4f) - 0.055f;
}

uint float_to_u8(float x) {
  return uint(clamp(linear_to_srgb(x) * 255.0f + 0.5f, 0.0f, 255.0f));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void synthesize_guides(uint3 tid : SV_DispatchThreadID) {
  if (tid.x >= pc.width || tid.y >= pc.height) return;

  float2 uv = (float2(tid.xy) + 0.5f) / float2(float(pc.width), float(pc.height));
  uint checker = ((tid.x >> 5) ^ (tid.y >> 5)) & 1u;
  float tint = 0.15f * float(pc.view_index);
  float wave = 0.05f * sin(float(pc.frame_index) * 0.25f + uv.x * 6.2831853f);

  float3 albedo = checker != 0
      ? float3(0.55f + tint, 0.35f, 0.25f)
      : float3(0.22f, 0.45f + tint, 0.62f);
  albedo = clamp(albedo, 0.05f, 0.95f);

  float3 hdr = albedo * (0.85f + 0.35f * uv.y + wave);
  float3 normal = normalize(float3(uv.x * 0.2f - 0.1f, uv.y * 0.2f - 0.1f, 1.0f));
  float roughness = checker != 0 ? 0.35f : 0.65f;

  u_color_hdr[tid.xy] = float4(hdr, 1.0f);
  u_diffuse_albedo[tid.xy] = float4(albedo, 1.0f);
  u_specular_albedo[tid.xy] = float4(0.04f, 0.04f, 0.04f, 1.0f);
  u_normal_roughness[tid.xy] = float4(normal, roughness);
  u_depth[tid.xy] = 1.5f + 0.5f * uv.y;
  u_motion[tid.xy] = float2(0.0f, 0.0f);
  u_spec_hit_dist[tid.xy] = 2.0f;
}

// Aligned 4-pixel -> 3 x uint32 tightly packed RGB8 writer (Spec 4 / Pass 5).
// Requires (width * height) divisible by 4 (standard 1280x720, 640x480, etc.).
[shader("compute")]
[numthreads(256, 1, 1)]
void pack_rgb8(uint3 tid : SV_DispatchThreadID) {
  uint total_pixels = pc.width * pc.height;
  uint group_idx = tid.x;
  uint base_px = group_idx * 4u;
  if (base_px + 3u >= total_pixels) return;

  uint bytes[12];
  [unroll]
  for (uint i = 0; i < 4u; ++i) {
    uint px = base_px + i;
    uint2 xy = uint2(px % pc.width, px / pc.width);
    float3 hdr = u_denoised_hdr[xy].rgb;
    bytes[i * 3u + 0u] = float_to_u8(hdr.r);
    bytes[i * 3u + 1u] = float_to_u8(hdr.g);
    bytes[i * 3u + 2u] = float_to_u8(hdr.b);
  }

  uint w0 = bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24);
  uint w1 = bytes[4] | (bytes[5] << 8) | (bytes[6] << 16) | (bytes[7] << 24);
  uint w2 = bytes[8] | (bytes[9] << 8) | (bytes[10] << 16) | (bytes[11] << 24);

  uint out_base = group_idx * 3u;
  u_output_rgb8[out_base + 0u] = w0;
  u_output_rgb8[out_base + 1u] = w1;
  u_output_rgb8[out_base + 2u] = w2;
}
