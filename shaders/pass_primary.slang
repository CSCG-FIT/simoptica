// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

// Pass 1: PrimaryGBuffer + DLSS-RR Guides + 20B CompactMaterial + ExceptionQueue
import simoptica_common;

[shader("compute")]
[numthreads(16, 16, 1)]
void pass_primary(uint3 tid : SV_DispatchThreadID) {
  if (tid.x >= u_cam.width || tid.y >= u_cam.height) return;

  uint pixel_idx = tid.y * u_cam.width + tid.x;
  float3 ray_o, ray_d;
  generate_camera_ray(tid.xy, float2(u_cam.jitter_x, u_cam.jitter_y), ray_o, ray_d);

  RayHit rh = trace_closest(ray_o, ray_d, u_cam.near_plane, u_cam.far_plane);

  if (!rh.hit) {
    // Sky miss -> fully shaded here; mark kCompactFlagException so Pass 2/3a skip it
    // without enqueueing redundant Pass 3b ExceptionFullTrace work.
    u_visibility[tid.xy] = uint2(0xFFFFFFFFu, 0u);
    u_depth[tid.xy] = u_cam.far_plane;
    u_motion[tid.xy] = float2(0.0f, 0.0f);
    u_diffuse_albedo[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_specular_albedo[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_normal_roughness[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_spec_hit_dist[tid.xy] = 0.0f;
    u_aov_material[tid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    u_aov_irradiance[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_aov_base_color[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_radiance_hdr[tid.xy] = float4(eval_environment(ray_d), 1.0f);

    CompactMat exc = (CompactMat)0;
    exc.flags = kCompactFlagException | kCompactFlagSky;
    exc.shading_normal = float3(0.0f, 1.0f, 0.0f);
    write_compact_material(pixel_idx, exc);
    return;
  }

  float3 ray_ox, ray_dx, ray_oy, ray_dy;
  generate_camera_ray(tid.xy + uint2(1u, 0u), float2(u_cam.jitter_x, u_cam.jitter_y), ray_ox, ray_dx);
  generate_camera_ray(tid.xy + uint2(0u, 1u), float2(u_cam.jitter_x, u_cam.jitter_y), ray_oy, ray_dy);
  SurfaceHit hit = evaluate_surface_ex(rh.instance_idx, rh.prim_idx, rh.bary, ray_d, true, ray_o, ray_dx, ray_dy);
  u_visibility[tid.xy] = uint2(rh.instance_idx, rh.prim_idx);

  // Linear view-space positive depth along camera forward axis
  float3 cam_p = mul(u_cam.camera_from_world, float4(hit.world_pos, 1.0f)).xyz;
  float linear_depth = max(-cam_p.z, u_cam.near_plane);
  u_depth[tid.xy] = linear_depth;

  // Screen-space motion vector with per-camera vertex_revision & topology_revision gating (Codex M1 #7)
  float2 mv = float2(0.0f, 0.0f);
  GpuInstancePrev iprev = u_inst_prev[rh.instance_idx];
  if (iprev.valid_motion != 0u) {
    float3 prev_local = (iprev.has_prev_verts != 0u) ? hit.prev_world_pos : hit.local_pos;
    float3 prev_wp = mul(iprev.prev_model, float4(prev_local, 1.0f)).xyz;
    float4 prev_clip = mul(u_cam.prev_clip_from_world, float4(prev_wp, 1.0f));
    float4 curr_clip = mul(u_cam.clip_from_world, float4(hit.world_pos, 1.0f));
    if (prev_clip.w > 1e-5f && curr_clip.w > 1e-5f) {
      float2 prev_ndc = prev_clip.xy / prev_clip.w;
      float2 curr_ndc = curr_clip.xy / curr_clip.w;
      float2 prev_px = (prev_ndc * 0.5f + 0.5f) * float2(float(u_cam.width), float(u_cam.height));
      float2 curr_px = (curr_ndc * 0.5f + 0.5f) * float2(float(u_cam.width), float(u_cam.height));
      mv = prev_px - curr_px;
    }
  }
  u_motion[tid.xy] = mv;

  // Route transmission / BLEND / uncompactable materials (colored specular, clearcoat, extra opaque bounces) to ExceptionFullTrace
  float3 spec_col_diff = hit.specular_color - float3(1.0f, 1.0f, 1.0f);
  bool extra_opaque_bounces =
      (hit.max_surface_index > 1u) && (g_globals.max_diffuse_bounces > 0u) &&
      (hit.max_surface_index > g_globals.max_diffuse_bounces);
  bool compact_ok = (hit.transmission <= 0.001f) &&
                    (hit.alpha_mode != 2u) &&
                    (hit.clearcoat_factor <= 0.001f) &&
                    (dot(spec_col_diff, spec_col_diff) < 1e-6f) &&
                    (hit.max_surface_index <= g_globals.max_surface_index) &&
                    !extra_opaque_bounces;
  bool is_exception = !compact_ok;

  if (is_exception) {
    CompactMat exc = (CompactMat)0;
    exc.flags = kCompactFlagException;
    exc.shading_normal = hit.shading_normal;
    write_compact_material(pixel_idx, exc);
    u_radiance_hdr[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_diffuse_albedo[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_specular_albedo[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_normal_roughness[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_spec_hit_dist[tid.xy] = 0.0f;
    u_aov_material[tid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    u_aov_irradiance[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_aov_base_color[tid.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    uint slot;
    InterlockedAdd(u_exception_queue[0], 1u, slot);
    u_exception_queue[slot + 1u] = pixel_idx;
    return;
  }

  // Regular opaque / alpha-tested surface -> write 20B CompactMaterial + DLSS-RR guides
  float3 n_view = hit.shading_normal;
  if (dot(n_view, -ray_d) < 0.0f) n_view = -n_view;

  CompactMat cm;
  cm.base_color = hit.base_color;
  cm.roughness = hit.roughness;
  cm.metallic = hit.metallic;
  cm.specular_factor = hit.specular_factor;
  cm.clearcoat_factor = hit.clearcoat_factor;
  cm.clearcoat_roughness = hit.clearcoat_roughness;
  cm.shading_normal = n_view;
  cm.emissive = hit.emissive;
  cm.ior = hit.ior;
  cm.flags = hit.double_sided ? kCompactFlagDoubleSided : 0u;
  write_compact_material(pixel_idx, cm);

  float3 f0 = f0_from_material(hit.base_color, hit.metallic, hit.ior, hit.specular_factor, hit.specular_color);
  float3 diff_alb = hit.base_color * (1.0f - hit.metallic);
  float ndotv = max(dot(n_view, -ray_d), 0.0f);
  u_diffuse_albedo[tid.xy] = float4(diff_alb, 1.0f);
  u_specular_albedo[tid.xy] = float4(env_brdf_approx(f0, hit.roughness, ndotv), 1.0f);
  u_normal_roughness[tid.xy] = float4(n_view, hit.roughness);
  u_aov_material[tid.xy] = float4(hit.metallic, hit.roughness, hit.ior * 0.25f, hit.transmission);
  u_aov_base_color[tid.xy] = float4(hit.base_color, 1.0f);

  // Specular reflection primary hit distance for DLSS-RR specular guide
  float spec_dist = 0.0f;
  if (hit.roughness < 0.45f) {
    float3 refl_d = reflect(ray_d, n_view);
    if (dot(refl_d, hit.geom_normal) > 0.0f) {
      RayHit srh = trace_closest(offset_ray(hit.world_pos, hit.geom_normal), refl_d, 0.0f, 100.0f);
      spec_dist = srh.hit ? srh.t : 100.0f;
    }
  }
  u_spec_hit_dist[tid.xy] = spec_dist;
}
