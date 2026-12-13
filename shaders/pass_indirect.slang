// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

// Pass 3a: IndirectGI (1xI iterative path state machine, G-buffer unpacked outside I loop)
// Pass 3b: ExceptionFullTrace (Indirect Dispatch for glass/water/BLEND/clearcoat/colored-spec/sky up to 32+ bounces)
import simoptica_common;

float fresnel_dielectric_exact(float cos_i, float eta) {
  float sin2_t = eta * eta * max(0.0f, 1.0f - cos_i * cos_i);
  if (sin2_t >= 1.0f) return 1.0f;  // Total internal reflection
  float cos_t = sqrt(max(0.0f, 1.0f - sin2_t));
  float rs = (eta * cos_i - cos_t) / max(eta * cos_i + cos_t, 1e-6f);
  float rp = (cos_i - eta * cos_t) / max(cos_i + eta * cos_t, 1e-6f);
  return 0.5f * (rs * rs + rp * rp);
}

// Helper: trace iterative bounce continuation from an already-evaluated opaque surface.
// Supports secondary hits on BLEND & transmissive glass/water cleanly (Codex M1 #23, #24).
float3 trace_indirect_continuation(float3 start_pos, float3 start_n_geom, float3 start_n, float3 start_v,
                                   float3 base_color, float roughness, float metallic,
                                   float ior, float spec_factor,
                                   uint max_surface_index, uint max_diffuse_bounces, inout uint rng) {
  float3 L_indirect = float3(0.0f);
  float3 throughput = float3(1.0f);

  float3 P = start_pos;
  float3 N = start_n;
  float3 N_geom = start_n_geom;
  float3 V = start_v;
  float3 bc = base_color;
  float rough = roughness;
  float metal = metallic;
  float cur_ior = ior;
  float cur_sf = spec_factor;
  float3 cur_sc = float3(1.0f);
  float cur_cc = 0.0f;
  float cur_cc_r = 0.02f;
  uint cur_msi = 1u;
  bool in_medium = false;
  float3 medium_sigma_a = float3(0.0f);
  uint diffuse_bounces = 0u;

  for (uint bounce = 1u; bounce <= max_surface_index; ++bounce) {
    uint eff_max_diff = (max_diffuse_bounces == 0u) ? 0u : max(max_diffuse_bounces, cur_msi);
    float3 next_dir;
    float3 lobe_w;
    if (!sample_opaque_pbr_lobe(
            N, N_geom, V, bc, rough, metal, cur_ior, cur_sf, cur_sc, cur_cc, cur_cc_r,
            eff_max_diff, diffuse_bounces, rng, next_dir, lobe_w)) {
      break;
    }
    throughput *= lobe_w;

    if (max(throughput.r, max(throughput.g, throughput.b)) < 1e-6f) break;

    float3 ray_o = offset_ray(P, N_geom);
    float3 ray_d = next_dir;
    uint skip_inst = 0xFFFFFFFFu;
    uint skip_prim = 0u;
    float skip_tmax = 0.0f;

    // Traverse transparent/BLEND secondary interfaces respecting max_surface_index (Codex P1-5/P1-7)
    bool hit_opaque = false;
    bool nee_evaluated = false;
    SurfaceHit sh;
    uint max_sub = max(8u, min(max_surface_index, 64u));
    for (uint sub = 0u; sub < max_sub; ++sub) {
      RayHit rh = trace_closest_skip(ray_o, ray_d, 0.0f, 100.0f, skip_inst, skip_prim, skip_tmax);
      if (!rh.hit) {
        L_indirect += throughput * eval_environment(ray_d);
        return L_indirect;
      }
      if (in_medium) {
        throughput *= exp(-medium_sigma_a * rh.t);
      }
      sh = evaluate_surface(rh.instance_idx, rh.prim_idx, rh.bary, ray_d);
      if (sh.alpha_mode == 2u && (sh.opacity <= 1e-4f || (sh.transmission <= 0.001f && sh.opacity < 0.999f))) {
        if (sh.opacity <= 1e-4f || rand_f32(rng) > sh.opacity) {
          ray_o = offset_ray(sh.world_pos, -sh.geom_normal);
          skip_inst = rh.instance_idx;
          skip_prim = rh.prim_idx;
          skip_tmax = 0.0f;
          continue;
        }
      }
      float eff_trans = sh.transmission * (1.0f - sh.metallic);
      if (eff_trans > 0.001f) {
        L_indirect += throughput * sh.emissive;
        if (sh.front_face) {
          float3 dummy_irr;
          float3 nee_t = evaluate_direct_lights(
              sh.world_pos, sh.geom_normal, sh.shading_normal, -ray_d,
              sh.base_color, sh.roughness, sh.metallic,
              sh.ior, sh.specular_factor, sh.specular_color,
              sh.clearcoat_factor, sh.clearcoat_roughness, rng, dummy_irr, sh.transmission);
          L_indirect += throughput * min(nee_t, float3(10.0f));
        }
        if (rand_f32(rng) < eff_trans) {
          float cos_i = clamp(dot(-ray_d, sh.shading_normal), 0.0f, 1.0f);
          float eta = sh.front_face ? (1.0f / max(sh.ior, 1.001f)) : max(sh.ior, 1.001f);
          float F = fresnel_dielectric_exact(cos_i, eta);
          float3 refr_d = refract(ray_d, sh.shading_normal, eta);
          bool tir = (dot(refr_d, refr_d) < 1e-6f);
          if (tir || rand_f32(rng) < F) {
            ray_o = offset_ray(sh.world_pos, sh.geom_normal);
            ray_d = normalize(reflect(ray_d, sh.shading_normal));
            skip_inst = 0xFFFFFFFFu;
            skip_prim = 0u;
            skip_tmax = 0.0f;
          } else {
            if (sh.front_face) {
              throughput *= sh.base_color;
            }
            float3 t_dir = normalize(refr_d);
            if (dot(t_dir, sh.geom_normal) >= 0.0f) {
              float3 gn_refr = refract(ray_d, sh.geom_normal, eta);
              t_dir = (dot(gn_refr, gn_refr) > 1e-6f) ? normalize(gn_refr) : ray_d;
            }
            float tb = transmission_backstep(sh.world_pos);
            ray_o = sh.world_pos - t_dir * tb;
            ray_d = t_dir;
            skip_inst = rh.instance_idx;
            skip_prim = rh.prim_idx;
            skip_tmax = tb * 2.0f;
            in_medium = sh.front_face;
            if (in_medium) {
              float3 att_c = clamp(sh.attenuation_color, 1e-4f, 1.0f);
              medium_sigma_a = -log(att_c) / max(sh.attenuation_distance, 1e-4f);
            } else {
              medium_sigma_a = float3(0.0f);
            }
          }
          continue;
        }
        hit_opaque = true;
        nee_evaluated = true;
        break;
      }
      hit_opaque = true;
      break;
    }
    if (!hit_opaque) break;

    if (!nee_evaluated) {
      L_indirect += throughput * sh.emissive;

      // Next-event estimation (direct lighting + soft shadows) at EVERY bounce including terminal x1!
      float3 dummy_irr;
      float3 nee = evaluate_direct_lights(
          sh.world_pos, sh.geom_normal, sh.shading_normal, -ray_d,
          sh.base_color, sh.roughness, sh.metallic,
          sh.ior, sh.specular_factor, sh.specular_color,
          sh.clearcoat_factor, sh.clearcoat_roughness, rng, dummy_irr);
      L_indirect += throughput * min(nee, float3(10.0f));
    }

    if (bounce == max_surface_index) break;

    if (bounce >= 1u) {
      float lum_max = max(throughput.r, max(throughput.g, throughput.b));
      float p_survive = clamp(lum_max, 0.05f, 0.85f);
      if (rand_f32(rng) > p_survive) break;
      throughput /= p_survive;
    }

    P = sh.world_pos;
    N = sh.shading_normal;
    N_geom = sh.geom_normal;
    V = -ray_d;
    bc = sh.base_color;
    rough = sh.roughness;
    metal = sh.metallic;
    cur_ior = sh.ior;
    cur_sf = sh.specular_factor;
    cur_sc = sh.specular_color;
    cur_cc = sh.clearcoat_factor;
    cur_cc_r = sh.clearcoat_roughness;
    cur_msi = sh.max_surface_index;
  }

  return L_indirect;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void pass_indirect_regular(uint3 tid : SV_DispatchThreadID) {
  if (tid.x >= u_cam.width || tid.y >= u_cam.height) return;

  uint pixel_idx = tid.y * u_cam.width + tid.x;
  CompactMat cm = read_compact_material(pixel_idx);
  if ((cm.flags & kCompactFlagException) != 0u) return;

  uint I = g_globals.indirect_samples;
  if (I == 0u) return;

  uint2 vis = u_visibility[tid.xy];
  if (vis.x == 0xFFFFFFFFu) return;

  float3 ray_o, ray_d;
  generate_camera_ray(tid.xy, float2(u_cam.jitter_x, u_cam.jitter_y), ray_o, ray_d);
  float linear_depth = u_depth[tid.xy];
  float3 local_dir = mul(u_cam.camera_from_world, float4(ray_d, 0.0f)).xyz;
  float ray_t = linear_depth / max(-local_dir.z, 1e-6f);
  float3 world_pos = ray_o + ray_d * ray_t;
  float3 V = -ray_d;
  float3 N_geom = evaluate_geom_normal(vis.x, vis.y, ray_d);
  float3 N = cm.shading_normal;
  if (dot(N, V) < 0.0f) N = -N;

  uint rng = init_rng(tid.xy, u_cam.frame_index, g_globals.seed_salt ^ 0x2468ACE1u ^ (u_cam.view_index * 193u));
  float3 gi_sum = float3(0.0f);
  uint max_si = max(1u, g_globals.max_surface_index);
  uint max_diff_b = g_globals.max_diffuse_bounces;
  for (uint s = 0; s < I; ++s) {
    gi_sum += trace_indirect_continuation(
        world_pos, N_geom, N, V, cm.base_color, cm.roughness, cm.metallic,
        cm.ior, cm.specular_factor, max_si, max_diff_b, rng);
  }
  float3 gi = gi_sum / float(I);
  float4 cur = u_radiance_hdr[tid.xy];
  u_radiance_hdr[tid.xy] = float4(cur.rgb + gi, 1.0f);
}

// ---------------------------------------------------------------------------
// Pass 3b: ExceptionFullTrace (full iterative path including 16-32+ bounce refraction/volume,
// energy-conserving partial transmission, BLEND, clearcoat, colored specular, and sky)
// ---------------------------------------------------------------------------
[shader("compute")]
[numthreads(1, 1, 1)]
void prepare_exception_dispatch(uint3 tid : SV_DispatchThreadID) {
  if (tid.x != 0u) return;
  uint exc_count = u_exception_queue[0];
  u_indirect_dispatch[0] = (exc_count + 63u) / 64u;
  u_indirect_dispatch[1] = 1u;
  u_indirect_dispatch[2] = 1u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void pass_exception_trace(uint3 tid : SV_DispatchThreadID) {
  uint exc_count = u_exception_queue[0];
  if (tid.x >= exc_count) return;

  uint pixel_idx = u_exception_queue[tid.x + 1u];
  uint2 px = uint2(pixel_idx % u_cam.width, pixel_idx / u_cam.width);
  if (px.x >= u_cam.width || px.y >= u_cam.height) return;

  float3 cam_o, cam_d, cam_ox, cam_dx, cam_oy, cam_dy;
  generate_camera_ray(px, float2(u_cam.jitter_x, u_cam.jitter_y), cam_o, cam_d);
  generate_camera_ray(px + uint2(1u, 0u), float2(u_cam.jitter_x, u_cam.jitter_y), cam_ox, cam_dx);
  generate_camera_ray(px + uint2(0u, 1u), float2(u_cam.jitter_x, u_cam.jitter_y), cam_oy, cam_dy);

  uint spp = max(1u, max(g_globals.direct_samples, g_globals.indirect_samples));
  uint rng = init_rng(px, u_cam.frame_index, g_globals.seed_salt ^ 0xCAFEBABEu ^ (u_cam.view_index * 311u));

  float3 color_sum = float3(0.0f);
  float3 irr_sum = float3(0.0f);
  float3 guide_albedo = float3(0.0f);
  float3 guide_base_color = float3(0.0f);
  float3 guide_spec = float3(0.04f);
  float4 guide_norm_rough = float4(0.0f, 1.0f, 0.0f, 0.1f);
  float4 guide_material = float4(0.0f, 0.0f, 0.0f, 0.0f);
  bool guides_set = false;

  uint global_max_si = max(1u, g_globals.max_surface_index);
  uint max_diff_b = g_globals.max_diffuse_bounces;

  for (uint s = 0; s < spp; ++s) {
    float3 ray_o = cam_o;
    float3 ray_d = cam_d;
    float3 throughput = float3(1.0f);
    float3 sample_rad = float3(0.0f);
    float3 sample_irr = float3(0.0f);
    bool in_medium = false;
    float3 medium_sigma_a = float3(0.0f);
    uint max_depth = global_max_si;
    uint diffuse_bounces = 0u;
    uint depth = 0u;
    uint null_hits = 0u;
    uint skip_inst = 0xFFFFFFFFu;
    uint skip_prim = 0u;
    float skip_tmax = 0.0f;

    while (depth <= max_depth) {
      float ray_tmin = (depth == 0u && null_hits == 0u) ? u_cam.near_plane : 0.0f;
      float ray_tmax = (depth == 0u) ? u_cam.far_plane : 100.0f;
      RayHit rh = trace_closest_skip(ray_o, ray_d, ray_tmin, ray_tmax, skip_inst, skip_prim, skip_tmax);
      if (!rh.hit) {
        sample_rad += throughput * eval_environment(ray_d);
        break;
      }

      if (in_medium) {
        throughput *= exp(-medium_sigma_a * rh.t);
      }

      bool is_primary_hit = (depth == 0u && null_hits == 0u);
      SurfaceHit sh = evaluate_surface_ex(
          rh.instance_idx, rh.prim_idx, rh.bary, ray_d, is_primary_hit, cam_o, cam_dx, cam_dy);

      // Stochastic alpha BLEND pass-through without consuming surface depth budget (Codex P1-1/P1-6)
      if (sh.alpha_mode == 2u && (sh.opacity <= 1e-4f || (sh.transmission <= 0.001f && sh.opacity < 0.999f))) {
        if (sh.opacity <= 1e-4f || rand_f32(rng) > sh.opacity) {
          if (++null_hits > 32u) break;
          ray_o = offset_ray(sh.world_pos, -sh.geom_normal);
          skip_inst = rh.instance_idx;
          skip_prim = rh.prim_idx;
          skip_tmax = 0.0f;
          continue;
        }
      }

      max_depth = max(max_depth, sh.max_surface_index);

      if (s == 0u && !guides_set) {
        float3 n_view = (dot(sh.shading_normal, -ray_d) < 0.0f) ? -sh.shading_normal : sh.shading_normal;
        float ndotv_g = max(dot(n_view, -ray_d), 0.0f);
        float3 f0_g = f0_from_material(sh.base_color, sh.metallic, sh.ior, sh.specular_factor, sh.specular_color);
        guide_albedo = sh.base_color * (1.0f - sh.metallic);
        guide_base_color = sh.base_color;
        float3 base_spec_g = env_brdf_approx(f0_g, sh.roughness, ndotv_g);
        if (sh.clearcoat_factor > 1e-4f) {
          float3 cc_spec_g = env_brdf_approx(float3(0.04f), sh.clearcoat_roughness, ndotv_g) * sh.clearcoat_factor;
          guide_spec = clamp(base_spec_g * (1.0f - cc_spec_g) + cc_spec_g, 0.0f, 1.0f);
        } else {
          guide_spec = base_spec_g;
        }
        guide_norm_rough = float4(n_view, sh.roughness);
        guide_material = float4(sh.metallic, sh.roughness, sh.ior * 0.25f, sh.transmission);
        guides_set = true;
      }

      sample_rad += throughput * sh.emissive;

      // Energy-conserving dielectric/metallic transmission + reflection + diffuse mix
      float eff_trans = sh.transmission * (1.0f - sh.metallic);
      if (eff_trans > 0.001f) {
        // Direct lighting: specular + (1 - transmission) diffuse lobe on front faces
        if (sh.front_face) {
          float3 hit_irr;
          float3 direct_l = evaluate_direct_lights(
              sh.world_pos, sh.geom_normal, sh.shading_normal, -ray_d,
              sh.base_color, sh.roughness, sh.metallic,
              sh.ior, sh.specular_factor, sh.specular_color,
              sh.clearcoat_factor, sh.clearcoat_roughness, rng, hit_irr, sh.transmission);
          sample_rad += throughput * direct_l;
          if (depth == 0u) sample_irr += hit_irr;
        }

        if (depth == max_depth) break;

        float3 H = sh.shading_normal;
        if (sh.roughness > 0.03f) {
          H = sample_ggx_vndf(
              sh.shading_normal, -ray_d, max(sh.roughness * sh.roughness, 0.002f), rand_f32(rng), rand_f32(rng));
          if (dot(H, -ray_d) <= 0.0f) H = sh.shading_normal;
        }

        float cos_h = clamp(dot(-ray_d, H), 0.0f, 1.0f);
        float eta = sh.front_face ? (1.0f / max(sh.ior, 1.001f)) : max(sh.ior, 1.001f);
        float F_diel = fresnel_dielectric_exact(cos_h, eta);
        float3 F_cond = fresnel_schlick(cos_h, sh.base_color);
        float3 refr_d = refract(ray_d, H, eta);
        bool tir = (dot(refr_d, refr_d) < 1e-6f);

        float3 R_tot = tir ? lerp(float3(1.0f), F_cond, sh.metallic)
                           : lerp(float3(F_diel), F_cond, sh.metallic);
        float r_scalar = max(R_tot.r, max(R_tot.g, R_tot.b));
        float t_weight = tir ? 0.0f : (1.0f - F_diel) * eff_trans;
        float d_weight = tir ? 0.0f : (1.0f - F_diel) * (1.0f - sh.metallic) * (1.0f - sh.transmission);
        float total_w = max(r_scalar + t_weight + d_weight, 1e-5f);
        float p_spec = tir ? 1.0f : clamp(r_scalar / total_w, 0.02f, 0.98f);
        float td_sum = t_weight + d_weight;
        float p_trans = (td_sum > 1e-6f) ? ((1.0f - p_spec) * (t_weight / td_sum)) : 0.0f;
        float p_diff = max(0.0f, 1.0f - p_spec - p_trans);

        float u_pick = rand_f32(rng);
        if (u_pick < p_spec) {
          float3 refl_d = reflect(ray_d, H);
          if (dot(refl_d, sh.geom_normal) <= 0.0f) refl_d = reflect(ray_d, sh.geom_normal);
          throughput *= R_tot / max(p_spec, 1e-4f);
          ray_o = offset_ray(sh.world_pos, sh.geom_normal);
          ray_d = normalize(refl_d);
          skip_inst = 0xFFFFFFFFu;
          skip_prim = 0u;
          skip_tmax = 0.0f;
        } else if (u_pick < p_spec + p_trans) {
          float trans_weight = t_weight / max(p_trans, 1e-4f);
          throughput *= trans_weight;
          if (sh.front_face) {
            throughput *= sh.base_color;
          }
          float3 t_dir = normalize(refr_d);
          if (dot(t_dir, sh.geom_normal) >= 0.0f) {
            float3 gn_refr = refract(ray_d, sh.geom_normal, eta);
            t_dir = (dot(gn_refr, gn_refr) > 1e-6f) ? normalize(gn_refr) : ray_d;
          }
          float tb = transmission_backstep(sh.world_pos);
          ray_o = sh.world_pos - t_dir * tb;
          ray_d = t_dir;
          skip_inst = rh.instance_idx;
          skip_prim = rh.prim_idx;
          skip_tmax = tb * 2.0f;
          in_medium = sh.front_face;
          if (in_medium) {
            float3 att_c = clamp(sh.attenuation_color, 1e-4f, 1.0f);
            medium_sigma_a = -log(att_c) / max(sh.attenuation_distance, 1e-4f);
          } else {
            medium_sigma_a = float3(0.0f);
          }
        } else {
          if (max_diff_b > 0u && diffuse_bounces >= max_diff_b) break;
          ++diffuse_bounces;
          float3 next_dir = sample_cosine_hemisphere(sh.shading_normal, rand_f32(rng), rand_f32(rng));
          if (dot(next_dir, sh.geom_normal) <= 0.0f) break;
          float diff_weight = d_weight / max(p_diff, 1e-4f);
          throughput *= diff_weight * sh.base_color;
          ray_o = offset_ray(sh.world_pos, sh.geom_normal);
          ray_d = normalize(next_dir);
          skip_inst = 0xFFFFFFFFu;
          skip_prim = 0u;
          skip_tmax = 0.0f;
        }
        ++depth;
        continue;
      }

      // Standard opaque / clearcoat / colored-specular surface hit along exception ray
      float3 hit_irr;
      float3 nee = evaluate_direct_lights(
          sh.world_pos, sh.geom_normal, sh.shading_normal, -ray_d,
          sh.base_color, sh.roughness, sh.metallic,
          sh.ior, sh.specular_factor, sh.specular_color,
          sh.clearcoat_factor, sh.clearcoat_roughness, rng, hit_irr);
      sample_rad += throughput * nee;
      if (depth == 0u) sample_irr += hit_irr;

      if (depth == max_depth) break;

      if (depth >= 2u) {
        float lum_max = max(throughput.r, max(throughput.g, throughput.b));
        float p_survive = clamp(lum_max, 0.05f, 0.85f);
        if (rand_f32(rng) > p_survive) break;
        throughput /= p_survive;
      }

      uint eff_max_diff = (max_diff_b == 0u) ? 0u : max(max_diff_b, sh.max_surface_index);
      float3 next_dir;
      float3 lobe_w;
      if (!sample_opaque_pbr_lobe(
              sh.shading_normal, sh.geom_normal, -ray_d,
              sh.base_color, sh.roughness, sh.metallic,
              sh.ior, sh.specular_factor, sh.specular_color,
              sh.clearcoat_factor, sh.clearcoat_roughness,
              eff_max_diff, diffuse_bounces, rng, next_dir, lobe_w)) {
        break;
      }
      throughput *= lobe_w;
      if (max(throughput.r, max(throughput.g, throughput.b)) < 1e-6f) break;
      ray_o = offset_ray(sh.world_pos, sh.geom_normal);
      ray_d = normalize(next_dir);
      skip_inst = 0xFFFFFFFFu;
      skip_prim = 0u;
      skip_tmax = 0.0f;
      ++depth;
    }

    color_sum += sample_rad;
    irr_sum += sample_irr;
  }

  float inv_spp = 1.0f / float(spp);
  u_radiance_hdr[px] = float4(color_sum * inv_spp, 1.0f);
  u_aov_irradiance[px] = float4(irr_sum * inv_spp, 1.0f);
  if (guides_set) {
    u_diffuse_albedo[px] = float4(guide_albedo, 1.0f);
    u_aov_base_color[px] = float4(guide_base_color, 1.0f);
    u_specular_albedo[px] = float4(guide_spec, 1.0f);
    u_normal_roughness[px] = guide_norm_rough;
    u_aov_material[px] = guide_material;
    u_spec_hit_dist[px] = 0.0f;
  } else {
    u_diffuse_albedo[px] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_aov_base_color[px] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_specular_albedo[px] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_normal_roughness[px] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    u_aov_material[px] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    u_spec_hit_dist[px] = 0.0f;
  }
}
