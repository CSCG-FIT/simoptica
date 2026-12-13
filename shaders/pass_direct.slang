// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

// Pass 2: DirectLighting (Compute, D=1..N) — skips exception pixels to avoid double energy
import simoptica_common;

[shader("compute")]
[numthreads(16, 16, 1)]
void pass_direct(uint3 tid : SV_DispatchThreadID) {
  if (tid.x >= u_cam.width || tid.y >= u_cam.height) return;

  uint pixel_idx = tid.y * u_cam.width + tid.x;
  CompactMat cm = read_compact_material(pixel_idx);
  if ((cm.flags & kCompactFlagException) != 0u) {
    return;
  }

  uint2 vis = u_visibility[tid.xy];
  if (vis.x == 0xFFFFFFFFu) return;

  float3 ray_o, ray_d;
  generate_camera_ray(tid.xy, float2(u_cam.jitter_x, u_cam.jitter_y), ray_o, ray_d);
  float3 V = -ray_d;

  // Reconstruct exact world hit position from linear view-space depth
  float linear_depth = u_depth[tid.xy];
  float3 local_dir = mul(u_cam.camera_from_world, float4(ray_d, 0.0f)).xyz;
  float ray_t = linear_depth / max(-local_dir.z, 1e-6f);
  float3 world_pos = ray_o + ray_d * ray_t;

  // Recover exact triangle geometric normal from visibility buffer (prevents bevel/horizon leaks)
  float3 N_geom = evaluate_geom_normal(vis.x, vis.y, ray_d);
  float3 N = cm.shading_normal;
  if (dot(N, V) < 0.0f) N = -N;

  uint rng = init_rng(tid.xy, u_cam.frame_index, g_globals.seed_salt ^ 0x13579BDFu ^ (u_cam.view_index * 97u));
  uint D = max(1u, g_globals.direct_samples);
  float3 direct_sum = float3(0.0f);
  float3 irr_sum = float3(0.0f);
  for (uint s = 0; s < D; ++s) {
    float3 irr;
    direct_sum += evaluate_direct_lights(
        world_pos, N_geom, N, V,
        cm.base_color, cm.roughness, cm.metallic,
        cm.ior, cm.specular_factor, float3(1.0f, 1.0f, 1.0f),
        cm.clearcoat_factor, cm.clearcoat_roughness, rng, irr);
    irr_sum += irr;
  }
  float inv_d = 1.0f / float(D);
  float3 radiance = cm.emissive + direct_sum * inv_d;
  u_radiance_hdr[tid.xy] = float4(radiance, 1.0f);
  u_aov_irradiance[tid.xy] = float4(irr_sum * inv_d, 1.0f);
}
