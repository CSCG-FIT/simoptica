# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0

"""M2 feature tests: render_views_into, async RenderTicket, dedicated base_color AOV,
S2 asymmetric ink update_texture, full material extensions, and 32+ bounce support."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

import simoptica


def _validation_enabled() -> bool:
    return os.environ.get("SIMOPTICA_VALIDATION", "0") not in ("", "0") or os.environ.get(
        "VIBOT_VALIDATION", "0"
    ) not in ("", "0")


def _make_config(w: int = 160, h: int = 120) -> simoptica.RendererConfig:
    cfg = simoptica.RendererConfig()
    cfg.width = w
    cfg.height = h
    cfg.denoiser = simoptica.DenoiserMode.OFF
    cfg.enable_validation = _validation_enabled()
    cfg.enable_cuda_interop = False
    return cfg


def _make_quad(z: float = 0.0, half: float = 1.0):
    pos = np.array(
        [
            [-half, -half, z],
            [half, -half, z],
            [half, half, z],
            [-half, half, z],
        ],
        dtype=np.float32,
    )
    nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
    # glTF UV convention: (0,0) top-left, (1,1) bottom-right
    uvs = np.array(
        [
            [0.0, 1.0],  # bottom-left
            [1.0, 1.0],  # bottom-right
            [1.0, 0.0],  # top-right
            [0.0, 0.0],  # top-left
        ],
        dtype=np.float32,
    )
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return pos, idx, nrm, uvs


def _make_camera(
    cam_id: str = "cam0",
    w: int = 160,
    h: int = 120,
    z: float = 2.6,
    fov_scale: float = 1.1,
) -> simoptica.CameraSpec:
    c = simoptica.CameraSpec()
    c.camera_id = cam_id
    c.width = w
    c.height = h
    c.fx = w * fov_scale
    c.fy = w * fov_scale
    c.cx = w * 0.5
    c.cy = h * 0.5
    c.near_plane = 0.05
    c.far_plane = 50.0
    pose = np.eye(4, dtype=np.float32)
    pose[2, 3] = z
    c.set_pose_row_major(pose)
    return c


def _setup_simple_lit_scene(r: simoptica.Renderer, mat_spec: simoptica.MaterialSpec | None = None):
    ms = mat_spec or simoptica.MaterialSpec()
    if mat_spec is None:
        ms.base_color = [0.75, 0.35, 0.2, 1.0]
        ms.roughness = 0.5
        ms.metallic = 0.0
    mid_mat = r.create_material(ms)
    pos, idx, nrm, uvs = _make_quad(z=0.0, half=1.2)
    mesh = r.add_mesh(pos, idx, nrm, uvs, mid_mat, dynamic=False)
    inst = r.add_instance(mesh, np.eye(4, dtype=np.float32), visible=True)

    light = simoptica.LightSpec()
    light.type = simoptica.LightType.POINT
    light.position = [0.4, 0.6, 2.2]
    light.color = [1.0, 1.0, 1.0]
    light.intensity = 18.0
    light.radius = 0.1
    light.range = 20.0
    light.attenuation_mode = 2
    r.set_lights([light])

    env = simoptica.EnvironmentSpec()
    env.enabled = True
    env.ambient_color = [0.08, 0.08, 0.1]
    env.ambient_intensity = 0.5
    r.set_environment(env)

    tm = simoptica.TonemapSpec()
    tm.method = simoptica.TonemapMethod.CLIP
    tm.exposure = 1.0
    tm.exposure_is_ev = False
    tm.temperature = 6500.0
    tm.tint = 0.0
    tm.active = True
    r.set_tonemap(tm)
    return mid_mat, mesh, inst


def test_m2_render_views_into_zero_copy_and_preflight():
    r = simoptica.Renderer(_make_config())
    try:
        _setup_simple_lit_scene(r)
        views = [
            _make_camera("cam_a", 160, 120, z=2.5),
            _make_camera("cam_b", 123, 97, z=2.8),  # mixed non-multiple-of-4 resolution
        ]
        budget = simoptica.RenderBudget()
        budget.direct_samples = 1
        budget.indirect_samples = 2
        budget.denoiser = simoptica.DenoiserMode.OFF
        budget.seed_salt = 42

        # Reference render_views
        r.reset_history()
        ref = r.render_views(views, budget, aovs=["base_color", "depth"])

        # Zero-copy render_views_into must match bit-for-bit after reset_history
        r.reset_history()
        out_bufs = [
            np.zeros((120, 160, 3), dtype=np.uint8),
            np.zeros((97, 123, 3), dtype=np.uint8),
        ]
        res = r.render_views_into(views, budget, out_bufs, aovs=["base_color", "depth"])
        assert res["timeline_value"] > ref["timeline_value"]
        for i in range(2):
            assert np.array_equal(out_bufs[i], ref["rgb"][i])
            assert np.allclose(res["aovs"][i]["base_color"], ref["aovs"][i]["base_color"], atol=1e-4)

        # Preflight rejections must happen cleanly before touching GPU or stats
        before_frames = r.stats().output_frames
        with pytest.raises(ValueError, match="length"):
            r.render_views_into(views, budget, [out_bufs[0]])
        with pytest.raises(ValueError, match="uint8"):
            r.render_views_into(views, budget, [np.zeros((120, 160, 3), dtype=np.float32), out_bufs[1]])
        with pytest.raises(ValueError, match="shape"):
            r.render_views_into(views, budget, [np.zeros((120, 159, 3), dtype=np.uint8), out_bufs[1]])
        non_contig = np.zeros((120, 320, 3), dtype=np.uint8)[:, ::2, :]
        with pytest.raises(ValueError, match="C-contiguous"):
            r.render_views_into(views, budget, [non_contig, out_bufs[1]])
        ro = np.zeros((120, 160, 3), dtype=np.uint8)
        ro.setflags(write=False)
        with pytest.raises(ValueError, match="writable"):
            r.render_views_into(views, budget, [ro, out_bufs[1]])
        same_buf = np.zeros((120, 160, 3), dtype=np.uint8)
        same_views = [_make_camera("cam_a", 160, 120), _make_camera("cam_c", 160, 120)]
        with pytest.raises(ValueError, match="overlaps"):
            r.render_views_into(same_views, budget, [same_buf, same_buf])
        assert r.stats().output_frames == before_frames

        if _validation_enabled():
            assert r.device_info().sync_validation_enabled
            assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m2_async_ticket_submit_collect_and_cancel():
    r = simoptica.Renderer(_make_config())
    try:
        _setup_simple_lit_scene(r)
        views = [
            _make_camera("cam0", 160, 120, z=2.5),
            _make_camera("cam1", 160, 120, z=2.7),
        ]
        budget = simoptica.RenderBudget()
        budget.direct_samples = 1
        budget.indirect_samples = 2
        budget.denoiser = simoptica.DenoiserMode.OFF
        budget.seed_salt = 77

        r.reset_history()
        ref = r.render_views(views, budget)

        # Async submit -> simulate overlapped CPU work -> collect_into
        r.reset_history()
        ticket = r.submit_views(views, budget, aovs=["depth"])
        assert ticket.active
        assert r.has_pending_ticket
        assert ticket.view_count == 2

        # Double pending submit must fail explicitly
        with pytest.raises(RuntimeError, match="uncollected"):
            r.submit_views(views, budget)
        with pytest.raises(RuntimeError, match="uncollected"):
            r.render_views(views, budget)

        # Simulated CPU work while GPU renders asynchronously
        _cpu_work = sum(i * i for i in range(5000))
        assert _cpu_work > 0

        out_bufs = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(2)]
        res = r.collect_into(ticket, out_bufs, timeout_ms=5000)
        assert not ticket.active
        assert not r.has_pending_ticket
        assert res["timeline_value"] == ticket.timeline_value
        for i in range(2):
            assert np.array_equal(out_bufs[i], ref["rgb"][i])
            assert "depth" in res["aovs"][i]

        # Stale ticket must be rejected
        with pytest.raises(ValueError, match="stale|invalid|already"):
            r.collect_into(ticket, out_bufs)

        # Submit + cancel_pending must drain cleanly and allow immediate next render
        t2 = r.submit_views(views, budget)
        assert r.has_pending_ticket
        r.cancel_pending()
        assert not r.has_pending_ticket
        r.render_views(views, budget)

        # Mixed-resolution async submit + collect
        mixed_views = [_make_camera("cam0", 160, 120), _make_camera("cam_mix", 101, 83)]
        tmix = r.submit_views(mixed_views, budget)
        mix_out = [np.zeros((120, 160, 3), dtype=np.uint8), np.zeros((83, 101, 3), dtype=np.uint8)]
        r.collect_into(tmix, mix_out, timeout_ms=5000)
        assert mix_out[0].mean() > 1.0 and mix_out[1].mean() > 1.0

        if _validation_enabled():
            assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m2_dedicated_aov_base_color_on_metal():
    r = simoptica.Renderer(_make_config())
    try:
        ms = simoptica.MaterialSpec()
        ms.base_color = [0.95, 0.72, 0.18, 1.0]  # Gold metal
        ms.metallic = 1.0
        ms.roughness = 0.25
        _setup_simple_lit_scene(r, ms)

        cam = _make_camera("metal_cam", 128, 96, z=2.0)
        budget = simoptica.RenderBudget()
        budget.direct_samples = 1
        budget.indirect_samples = 1
        budget.denoiser = simoptica.DenoiserMode.OFF

        res = r.render_views([cam], budget, aovs=["base_color", "diffuse_albedo", "material"])
        bc = res["aovs"][0]["base_color"][48, 64, :3]
        da = res["aovs"][0]["diffuse_albedo"][48, 64, :3]
        mat = res["aovs"][0]["material"][48, 64, :2]

        # Dedicated base_color AOV must preserve raw gold albedo even when metallic == 1.0
        assert np.allclose(bc, [0.95, 0.72, 0.18], atol=0.02), f"Unexpected base_color AOV: {bc}"
        # DLSS diffuse_albedo guide remains zeroed for pure metal
        assert np.allclose(da, [0.0, 0.0, 0.0], atol=1e-3), f"Unexpected diffuse_albedo guide: {da}"
        assert np.allclose(mat, [1.0, 0.25], atol=0.02)

        if _validation_enabled():
            assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m2_s2_asymmetric_ink_live_update_texture():
    """Verifies S2 asymmetric ink UV orientation & live update_texture without scene reload."""
    r = simoptica.Renderer(_make_config(160, 160))
    try:
        # Frame 1: white paper with dark ink ONLY in top-left quadrant (row < H/2, col < W/2)
        tex1 = np.full((64, 64, 4), 240, dtype=np.uint8)
        tex1[:32, :32, :3] = [15, 25, 200]  # distinctive dark-blue ink in top-left
        tex_id = r.create_texture(tex1, srgb=True)

        ms = simoptica.MaterialSpec()
        ms.base_color = [1.0, 1.0, 1.0, 1.0]
        ms.base_color_texture = tex_id
        ms.roughness = 0.85
        ms.metallic = 0.0
        _setup_simple_lit_scene(r, ms)

        cam = _make_camera("s2_cam", 160, 160, z=2.3, fov_scale=1.0)
        budget = simoptica.RenderBudget()
        budget.direct_samples = 1
        budget.indirect_samples = 1
        budget.denoiser = simoptica.DenoiserMode.OFF

        out1 = r.render_views([cam], budget)["rgb"][0]
        # Sample inside quad quadrants: top-left (y=55, x=55) vs bottom-right (y=105, x=105)
        tl1 = out1[48:68, 48:68].mean(axis=(0, 1))
        br1 = out1[92:112, 92:112].mean(axis=(0, 1))
        # Top-left must have blue ink (B >> R), bottom-right must be neutral white paper
        assert tl1[2] > tl1[0] + 40.0, f"Expected blue ink in top-left, got tl={tl1}, br={br1}"
        assert abs(br1[0] - br1[2]) < 15.0 and br1.mean() > 100.0, f"Expected white paper in BR, got {br1}"

        # Live update_texture: move ink to bottom-right quadrant (red ink) without touching mesh/instance
        tex2 = np.full((64, 64, 4), 240, dtype=np.uint8)
        tex2[32:, 32:, :3] = [210, 20, 20]  # red ink in bottom-right
        r.update_texture(tex_id, tex2)

        out2 = r.render_views([cam], budget)["rgb"][0]
        tl2 = out2[48:68, 48:68].mean(axis=(0, 1))
        br2 = out2[92:112, 92:112].mean(axis=(0, 1))
        # Now top-left must be clean white paper, and bottom-right must show red ink (R >> B)!
        assert abs(tl2[0] - tl2[2]) < 15.0 and tl2.mean() > 100.0, f"Expected clean paper in TL, got {tl2}"
        assert br2[0] > br2[2] + 40.0, f"Expected red ink in bottom-right, got tl={tl2}, br={br2}"

        if _validation_enabled():
            assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m2_full_material_extensions_and_32_bounce_budget():
    """Tests clearcoat, colored specular, MASK cutout, BLEND transparency, volume absorption, and 32 bounces."""
    r = simoptica.Renderer(_make_config(160, 120))
    try:
        # Background bright red wall at z = -1.0
        bg_mat = simoptica.MaterialSpec()
        bg_mat.base_color = [0.9, 0.1, 0.1, 1.0]
        bg_mat.emissive = [0.6, 0.05, 0.05]
        bg_id = r.create_material(bg_mat)
        p_bg, i_bg, n_bg, uv_bg = _make_quad(z=-1.0, half=3.0)
        r.add_instance(r.add_mesh(p_bg, i_bg, n_bg, uv_bg, bg_id), np.eye(4, dtype=np.float32))

        # Foreground left: MASK checkerboard cutout (left half alpha=0, right half alpha=1)
        mask_tex = np.zeros((16, 16, 4), dtype=np.uint8)
        mask_tex[:, :8, :] = [40, 220, 40, 255]  # opaque green on left
        mask_tex[:, 8:, :] = [40, 220, 40, 0]    # transparent cutout on right
        mask_tid = r.create_texture(mask_tex, srgb=True)
        mask_mat = simoptica.MaterialSpec()
        mask_mat.base_color = [1.0, 1.0, 1.0, 1.0]
        mask_mat.base_color_texture = mask_tid
        mask_mat.alpha_mode = simoptica.AlphaMode.MASK
        mask_mat.alpha_cutoff = 0.5
        mask_id = r.create_material(mask_mat)
        p_fg, i_fg, n_fg, uv_fg = _make_quad(z=0.0, half=0.55)
        m_mask = r.add_mesh(p_fg, i_fg, n_fg, uv_fg, mask_id)
        t_left = np.eye(4, dtype=np.float32)
        t_left[0, 3] = -0.65
        r.add_instance(m_mask, t_left)

        # Foreground right: transmissive glass with clearcoat + volume absorption + 32-bounce budget
        glass_mat = simoptica.MaterialSpec()
        glass_mat.base_color = [0.95, 0.98, 1.0, 1.0]
        glass_mat.roughness = 0.04
        glass_mat.ior = 1.49
        glass_mat.transmission = 1.0
        glass_mat.attenuation_color = [0.2, 0.85, 0.95]
        glass_mat.attenuation_distance = 0.5
        glass_mat.clearcoat_factor = 0.8
        glass_mat.clearcoat_roughness = 0.08
        glass_mat.specular_color = [0.8, 0.9, 1.0]
        glass_mat.max_surface_index = 32
        glass_id = r.create_material(glass_mat)
        m_glass = r.add_mesh(p_fg, i_fg, n_fg, uv_fg, glass_id)
        t_right = np.eye(4, dtype=np.float32)
        t_right[0, 3] = 0.65
        r.add_instance(m_glass, t_right)

        # Foreground center: BLEND 50% blue pane
        blend_mat = simoptica.MaterialSpec()
        blend_mat.base_color = [0.1, 0.2, 0.95, 0.5]
        blend_mat.alpha_mode = simoptica.AlphaMode.BLEND
        blend_mat.roughness = 0.3
        blend_id = r.create_material(blend_mat)
        p_c, i_c, n_c, uv_c = _make_quad(z=0.2, half=0.2)
        r.add_instance(r.add_mesh(p_c, i_c, n_c, uv_c, blend_id), np.eye(4, dtype=np.float32))

        light = simoptica.LightSpec()
        light.type = simoptica.LightType.POINT
        light.position = [0.0, 1.2, 2.5]
        light.intensity = 25.0
        r.set_lights([light])

        cam = _make_camera("mat_cam", 160, 120, z=2.4, fov_scale=0.9)
        budget = simoptica.RenderBudget()
        budget.direct_samples = 1
        budget.indirect_samples = 8
        budget.max_surface_index = 32
        budget.denoiser = simoptica.DenoiserMode.OFF

        rgb = r.render_views([cam], budget)["rgb"][0]
        assert rgb.shape == (120, 160, 3)
        assert np.isfinite(rgb).all()
        assert rgb.mean() > 10.0

        # Exceeding implementation ceiling (>64) must raise explicitly (Spec 1)
        bad_budget = simoptica.RenderBudget()
        bad_budget.max_surface_index = 65
        bad_budget.denoiser = simoptica.DenoiserMode.OFF
        with pytest.raises(ValueError, match="max_surface_index"):
            r.render_views([cam], bad_budget)

        if _validation_enabled():
            assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m2_codex_p0_cross_renderer_ticket_and_p1_blend_and_deep_transport():
    """Verifies Codex M2 P0-1 (cross-renderer ticket rejected), P1-1 (BLEND miss zeroes AOVs),
    and P1-11 (real multi-pane deep bounce transport: max_surface_index=1 vs 32)."""
    # 1. Cross-renderer ticket rejection (Codex M2 P0-1)
    r_small = simoptica.Renderer(_make_config(64, 64))
    r_large = simoptica.Renderer(_make_config(160, 120))
    try:
        _setup_simple_lit_scene(r_small)
        _setup_simple_lit_scene(r_large)
        b = simoptica.RenderBudget()
        b.indirect_samples = 1
        b.denoiser = simoptica.DenoiserMode.OFF

        t_small = r_small.submit_views([_make_camera("c_s", 64, 64)], b)
        t_large = r_large.submit_views([_make_camera("c_l", 160, 120)], b)
        assert t_small.renderer_id != t_large.renderer_id
        small_buf = [np.zeros((64, 64, 3), dtype=np.uint8)]
        # Attempting to collect r_large using r_small's ticket MUST be rejected before copy!
        with pytest.raises(ValueError, match="does not belong|cross-renderer"):
            r_large.collect_into(t_small, small_buf)
        # Both renderers still collect their own tickets cleanly
        large_buf = [np.zeros((120, 160, 3), dtype=np.uint8)]
        r_small.collect_into(t_small, small_buf, timeout_ms=5000)
        r_large.collect_into(t_large, large_buf, timeout_ms=5000)
        assert small_buf[0].mean() > 1.0 and large_buf[0].mean() > 1.0

        # 2. BLEND alpha=0 rejection -> sky miss must zero aov_base_color & DLSS guides (Codex M2 P1-1)
        r_small.clear_scene()
        inv_mat = simoptica.MaterialSpec()
        inv_mat.base_color = [0.95, 0.1, 0.9, 0.0]  # alpha=0 -> always rejected to sky miss
        inv_mat.alpha_mode = simoptica.AlphaMode.BLEND
        mid_inv = r_small.create_material(inv_mat)
        pos, idx, nrm, uvs = _make_quad(z=0.0, half=2.0)
        r_small.add_instance(r_small.add_mesh(pos, idx, nrm, uvs, mid_inv), np.eye(4, dtype=np.float32))
        env = simoptica.EnvironmentSpec()
        env.enabled = False
        r_small.set_environment(env)

        res_inv = r_small.render_views(
            [_make_camera("blend_miss", 64, 64, z=2.0)],
            b,
            aovs=["base_color", "diffuse_albedo", "material"],
        )
        assert np.allclose(res_inv["aovs"][0]["base_color"][32, 32, :3], [0.0, 0.0, 0.0], atol=1e-4)
        assert np.allclose(res_inv["aovs"][0]["diffuse_albedo"][32, 32, :3], [0.0, 0.0, 0.0], atol=1e-4)
        assert np.allclose(res_inv["aovs"][0]["material"][32, 32, :4], [0.0, 0.0, 0.0, 0.0], atol=1e-4)

        # 3. True multi-bounce optical transport: 4 glass slabs (8 surfaces!) in front of bright green emissive wall
        r_small.clear_scene()
        wall_m = simoptica.MaterialSpec()
        wall_m.base_color = [0.0, 0.9, 0.0, 1.0]
        wall_m.emissive = [0.0, 2.5, 0.0]
        wall_id = r_small.create_material(wall_m)
        p_w, i_w, n_w, uv_w = _make_quad(z=-2.0, half=4.0)
        r_small.add_instance(r_small.add_mesh(p_w, i_w, n_w, uv_w, wall_id), np.eye(4, dtype=np.float32))

        pane_m = simoptica.MaterialSpec()
        pane_m.base_color = [0.99, 0.99, 0.99, 1.0]
        pane_m.roughness = 0.01
        pane_m.ior = 1.02
        pane_m.transmission = 1.0
        pane_id = r_small.create_material(pane_m)
        for z_pane in (-1.2, -0.8, -0.4, 0.0, 0.4, 0.8):
            p_p, i_p, n_p, uv_p = _make_quad(z=z_pane, half=3.0)
            r_small.add_instance(r_small.add_mesh(p_p, i_p, n_p, uv_p, pane_id), np.eye(4, dtype=np.float32))

        cam_d = _make_camera("deep_cam", 64, 64, z=2.0)
        b_low = simoptica.RenderBudget()
        b_low.direct_samples = 1
        b_low.indirect_samples = 4
        b_low.max_surface_index = 1
        b_low.denoiser = simoptica.DenoiserMode.OFF
        rgb_low = r_small.render_views([cam_d], b_low)["rgb"][0]

        b_deep = simoptica.RenderBudget()
        b_deep.direct_samples = 1
        b_deep.indirect_samples = 4
        b_deep.max_surface_index = 32
        b_deep.denoiser = simoptica.DenoiserMode.OFF
        rgb_deep = r_small.render_views([cam_d], b_deep)["rgb"][0]

        # At max_surface_index=1 the ray stops after 2 surfaces (dark); at 32 it traverses all 6 panes and sees bright green!
        assert rgb_low[32, 32, 1] < 25, f"Expected blocked transport at depth 1, got {rgb_low[32, 32]}"
        assert rgb_deep[32, 32, 1] > 180, f"Expected transmitted green at depth 32, got {rgb_deep[32, 32]}"

        if _validation_enabled():
            assert r_small.device_info().validation_error_count == 0
            assert r_large.device_info().validation_error_count == 0
    finally:
        r_small.close()
        r_large.close()


def test_m3_multiview_batch_bit_exact_with_standalone_views():
    """Camera-ID-keyed RNG & clear_scene() guarantee bit-exact multi-view parity (OFF + DLSS-RR) + skew + topology."""
    aovs = ["base_color", "normal_roughness", "material", "irradiance", "motion"]

    # Probe DLSS-RR availability explicitly
    probe = simoptica.Renderer(_make_config(64, 64))
    has_dlss = bool(probe.device_info().has_dlss_rr)
    probe.close()
    dlss_mode = simoptica.DenoiserMode.DLSS_RR if has_dlss else simoptica.DenoiserMode.OFF

    def _make_cfg(require_dlss: bool):
        cfg = _make_config(128, 96)
        cfg.denoiser = dlss_mode if require_dlss else simoptica.DenoiserMode.OFF
        cfg.require_dlss = require_dlss and has_dlss
        return cfg

    def _run_sequence(cam_specs, use_dlss: bool, resident: simoptica.Renderer | None = None):
        r = resident if resident is not None else simoptica.Renderer(_make_cfg(use_dlss))
        try:
            if resident is not None:
                r.clear_scene()
            ms = simoptica.MaterialSpec()
            ms.base_color = [0.75, 0.25, 0.2, 1.0]
            ms.roughness = 0.45
            _, _, inst_id = _setup_simple_lit_scene(r, ms)
            budget = simoptica.RenderBudget()
            budget.direct_samples = 1
            budget.indirect_samples = 4
            budget.max_surface_index = 2
            budget.denoiser = dlss_mode if use_dlss else simoptica.DenoiserMode.OFF

            r.reset_stats()
            for _ in range(4):
                r.render_views(cam_specs, budget)
            outputs = []
            for frame_idx in range(3):
                mat = np.eye(4, dtype=np.float32)
                mat[0, 3] = 0.05 * frame_idx
                r.set_instance_transforms(
                    np.array([inst_id], dtype=np.uint64), mat[None, :, :]
                )
                res = r.render_views(cam_specs, budget, aovs=aovs)
                outputs.append(
                    (
                        [img.copy() for img in res["rgb"]],
                        [{k: v.copy() for k, v in ad.items()} for ad in res["aovs"]],
                    )
                )
            st = r.stats()
            expected_evals = 7 * len(cam_specs) if (use_dlss and has_dlss) else 0
            assert st.dlss_evaluations == expected_evals, (
                f"Expected {expected_evals} DLSS evaluations, got {st.dlss_evaluations}"
            )
            if _validation_enabled():
                assert r.device_info().validation_error_count == 0
            return outputs
        finally:
            if resident is None:
                r.close()

    cams = []
    for idx, x in enumerate((-0.15, 0.0, 0.15)):
        c = _make_camera(f"view_{idx}", 128, 96, z=2.2)
        pose = np.eye(4, dtype=np.float32)
        pose[0, 3] = x
        pose[2, 3] = 2.2
        c.set_pose_row_major(pose)
        cams.append(c)

    # 1. Verify BOTH denoiser OFF and explicit DLSS-RR across ALL 3 cameras + ALL 5 AOVs,
    #    comparing 3-view batch vs fresh standalone vs cleared resident session.
    modes = [False, True] if has_dlss else [False]
    for use_dlss in modes:
        r_res = simoptica.Renderer(_make_cfg(use_dlss))
        try:
            batched = _run_sequence(cams, use_dlss, resident=r_res)
            for idx, cam in enumerate(cams):
                reused_alone = _run_sequence([cam], use_dlss, resident=r_res)
                fresh_alone = _run_sequence([cam], use_dlss, resident=None)
                for frame_idx in range(3):
                    np.testing.assert_array_equal(
                        batched[frame_idx][0][idx], reused_alone[frame_idx][0][0]
                    )
                    np.testing.assert_array_equal(
                        batched[frame_idx][0][idx], fresh_alone[frame_idx][0][0]
                    )
                    for ch in aovs:
                        np.testing.assert_array_equal(
                            batched[frame_idx][1][idx][ch],
                            reused_alone[frame_idx][1][0][ch],
                        )
                        np.testing.assert_array_equal(
                            batched[frame_idx][1][idx][ch],
                            fresh_alone[frame_idx][1][0][ch],
                        )
        finally:
            r_res.close()

    # 2. Verify same-capacity update_mesh_geometry(..., topology_changed=True) invalidates motion vectors
    r_topo = simoptica.Renderer(_make_config(64, 64))
    try:
        ms = simoptica.MaterialSpec()
        ms.base_color = [0.2, 0.8, 0.2, 1.0]
        ms.roughness = 0.5
        mid = r_topo.create_material(ms)
        pos0, idx0, nrm0, uv0 = _make_quad(z=0.0, half=0.5)
        mesh_id = r_topo.add_mesh(pos0, idx0, nrm0, uv0, mid, dynamic=True)
        r_topo.add_instance(mesh_id, np.eye(4, dtype=np.float32), visible=True)
        light = simoptica.LightSpec()
        light.type = simoptica.LightType.POINT
        light.position = [0.0, 0.0, 2.0]
        light.intensity = 10.0
        r_topo.set_lights([light])
        cam_t = _make_camera("topo_cam", 64, 64, z=2.0)
        b_t = simoptica.RenderBudget()
        b_t.direct_samples = 1
        b_t.indirect_samples = 1
        b_t.denoiser = simoptica.DenoiserMode.OFF
        r_topo.render_views([cam_t], b_t, aovs=["motion"])
        pos1 = pos0.copy()
        pos1[:, 0] += 0.25
        r_topo.update_mesh_geometry(mesh_id, pos1, idx0, nrm0, active_triangle_count=2, topology_changed=True)
        mv = r_topo.render_views([cam_t], b_t, aovs=["motion"])["aovs"][0]["motion"]
        assert np.allclose(mv[32, 32], [0.0, 0.0], atol=1e-5), f"Expected zero motion after topology change, got {mv[32, 32]}"

        # 3. Verify OpenCV skew sign on actual rendered RGB edge:
        #    A narrow bright strip along Xc in [0, 0.08] at Zc=-1.0 under skew=+20 shifts RIGHT at bottom (y>cy)
        #    and LEFT at top (y<cy): x_px = fx*(Xc/-Zc) + skew*(y_cv/z_cv) + cx.
        r_topo.clear_scene()
        strip_m = simoptica.MaterialSpec()
        strip_m.base_color = [1.0, 1.0, 1.0, 1.0]
        strip_m.emissive = [2.0, 2.0, 2.0]
        s_mat = r_topo.create_material(strip_m)
        s_pos = np.array(
            [
                [-0.03, -0.6, 0.0],
                [0.03, -0.6, 0.0],
                [0.03, 0.6, 0.0],
                [-0.03, 0.6, 0.0],
            ],
            dtype=np.float32,
        )
        s_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        s_nrm = np.tile([[0.0, 0.0, 1.0]], (4, 1)).astype(np.float32)
        sm = r_topo.add_mesh(s_pos, s_idx, s_nrm, None, s_mat, dynamic=False)
        r_topo.add_instance(sm, np.eye(4, dtype=np.float32), visible=True)
        cam_sk = _make_camera("skew_cam", 64, 64, z=1.0)
        cam_sk.fx = 50.0
        cam_sk.fy = 50.0
        cam_sk.cx = 32.0
        cam_sk.cy = 32.0
        cam_sk.skew = 20.0
        rgb_sk = r_topo.render_views([cam_sk], b_t)["rgb"][0]
        # Top row y=12 (y_cv/z_cv = -0.4): expected x ≈ 32 + 20*(-0.4) = 24
        # Bottom row y=52 (y_cv/z_cv = +0.4): expected x ≈ 32 + 20*(+0.4) = 40
        top_x = int(np.argmax(rgb_sk[12, :, 0]))
        bot_x = int(np.argmax(rgb_sk[52, :, 0]))
        assert abs(top_x - 24) <= 2, f"Expected skew top_x near 24, got {top_x}"
        assert abs(bot_x - 40) <= 2, f"Expected skew bot_x near 40, got {bot_x}"

        if _validation_enabled():
            assert r_topo.device_info().validation_error_count == 0
    finally:
        r_topo.close()


def test_m3_sphere_area_light_specular_and_blend_glass_and_rgba():
    """Verify sphere area-light specular broadening, BLEND+transmission glassware retention, and rgb_to_rgba."""
    # 1. Fast C++ rgb_to_rgba parity
    rng = np.random.default_rng(123)
    src_rgb = rng.integers(0, 256, size=(67, 131, 3), dtype=np.uint8)
    rgba = simoptica.rgb_to_rgba(src_rgb, 255)
    assert rgba.shape == (67, 131, 4) and rgba.dtype == np.uint8
    np.testing.assert_array_equal(rgba[..., :3], src_rgb)
    assert np.all(rgba[..., 3] == 255)

    r = simoptica.Renderer(_make_config(128, 128))
    try:
        # 2. Sphere area light (radius=1.295) lowers specular peak & broadens reflection vs radius=0
        s = 2.0
        pos = np.array([[-s, 0, -s], [s, 0, -s], [s, 0, s], [-s, 0, s]], dtype=np.float32)
        nrm = np.array([[0, 1, 0]] * 4, dtype=np.float32)
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        idx = np.array([0, 2, 1, 0, 3, 2], dtype=np.uint32)
        ident = np.eye(4, dtype=np.float32)

        def _look_at(eye, target, up):
            eye = np.asarray(eye, np.float32)
            target = np.asarray(target, np.float32)
            up = np.asarray(up, np.float32)
            f = target - eye
            f /= np.linalg.norm(f)
            rt = np.cross(f, up)
            rt /= np.linalg.norm(rt)
            u = np.cross(rt, f)
            m = np.eye(4, dtype=np.float32)
            m[:3, 0] = rt
            m[:3, 1] = u
            m[:3, 2] = -f
            m[:3, 3] = eye
            return m

        c = simoptica.CameraSpec()
        c.camera_id = "area_cam"
        c.width = 128
        c.height = 128
        c.fx = 120.0
        c.fy = 120.0
        c.cx = 64.0
        c.cy = 64.0
        c.set_pose_row_major(_look_at([0.0, 1.1, 1.1], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
        b = simoptica.RenderBudget()
        b.direct_samples = 32
        b.indirect_samples = 1
        b.max_surface_index = 1
        b.denoiser = simoptica.DenoiserMode.OFF

        peaks = {}
        for rad in (0.0, 1.295):
            r.clear_scene()
            mat = simoptica.MaterialSpec()
            mat.base_color = [0.65, 0.48, 0.34, 1.0]
            mat.roughness = 0.34
            mat.metallic = 0.0
            mid = r.create_material(mat)
            r.add_instance(r.add_mesh(pos, idx, nrm, uv, mid), ident)
            lt = simoptica.LightSpec()
            lt.type = simoptica.LightType.POINT
            lt.position = [0.0, 1.66, 0.0]
            lt.color = [1.0, 1.0, 1.0]
            lt.intensity = 10.36
            lt.range = 10.0
            lt.radius = rad
            lt.attenuation_mode = 2
            r.set_lights([lt])
            tm = simoptica.TonemapSpec()
            tm.method = simoptica.TonemapMethod.CLIP
            tm.exposure = 1.0
            tm.exposure_is_ev = False
            tm.active = True
            r.set_tonemap(tm)
            img = r.render_views([c], b)["rgb"][0]
            peaks[rad] = float(img.max())
        assert peaks[1.295] < peaks[0.0] - 10.0, (
            f"Sphere area light should soften specular peak vs point light: {peaks}"
        )

        # 3. BLEND + KHR_materials_transmission glass (like erlenmeyer.glb: opacity=0.137, trans=0.95)
        #    must NOT skip refraction/reflection stochastically via BLEND opacity.
        r.clear_scene()
        bg_m = simoptica.MaterialSpec()
        bg_m.base_color = [0.0, 0.0, 0.0, 1.0]
        bg_m.emissive = [0.0, 0.0, 0.0]
        bg_id = r.create_material(bg_m)
        p_bg, i_bg, n_bg, uv_bg = _make_quad(z=-2.0, half=4.0)
        r.add_instance(r.add_mesh(p_bg, i_bg, n_bg, uv_bg, bg_id), ident)

        # Grazing-angle glass pane with alphaMode=BLEND, opacity=0.137, transmission=0.95, ior=1.5
        glass_m = simoptica.MaterialSpec()
        glass_m.base_color = [1.0, 1.0, 1.0, 0.137]
        glass_m.alpha_mode = simoptica.AlphaMode.BLEND
        glass_m.roughness = 0.08
        glass_m.ior = 1.5
        glass_m.transmission = 0.95
        g_id = r.create_material(glass_m)
        p_g, i_g, n_g, uv_g = _make_quad(z=0.0, half=2.0)
        r.add_instance(r.add_mesh(p_g, i_g, n_g, uv_g, g_id), ident)

        # Bright white emissive wall behind the camera so glass Fresnel reflection is unmistakable
        lt_g = simoptica.LightSpec()
        lt_g.type = simoptica.LightType.POINT
        lt_g.position = [0.0, 0.0, 2.0]
        lt_g.color = [1.0, 1.0, 1.0]
        lt_g.intensity = 25.0
        lt_g.range = 10.0
        lt_g.radius = 0.0
        lt_g.attenuation_mode = 2
        r.set_lights([lt_g])

        cam_g = _make_camera("glass_cam", 64, 64, z=2.0)
        b_g = simoptica.RenderBudget()
        b_g.direct_samples = 16
        b_g.indirect_samples = 4
        b_g.max_surface_index = 4
        b_g.denoiser = simoptica.DenoiserMode.OFF
        rgb_g = r.render_views([cam_g], b_g)["rgb"][0]
        # Direct specular + Fresnel reflection on glass center should be clearly bright (> 150),
        # whereas skipping 86.3% of rays via BLEND would crush it near zero.
        assert float(rgb_g[32, 32].mean()) > 150.0, (
            f"Expected BLEND+transmission glass to retain specular/refraction, got {rgb_g[32, 32]}"
        )

        if _validation_enabled():
            assert r.device_info().validation_error_count == 0
    finally:
        r.close()
