# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0

"""M2 stress & VVL/SyncVal torture suite: resize, clear_scene, error recovery,
full-screen 16-bounce transmission, multi-session reuse, and async ticket churn."""

from __future__ import annotations

import os

import numpy as np
import pytest

import simoptica


def _validation_enabled() -> bool:
    return os.environ.get("SIMOPTICA_VALIDATION", "0") not in ("", "0") or os.environ.get(
        "VIBOT_VALIDATION", "0"
    ) not in ("", "0")


def _make_cam(cam_id: str, w: int, h: int, z: float = 2.4) -> simoptica.CameraSpec:
    c = simoptica.CameraSpec()
    c.camera_id = cam_id
    c.width = w
    c.height = h
    c.fx = w * 0.9
    c.fy = w * 0.9
    c.cx = w * 0.5
    c.cy = h * 0.5
    c.near_plane = 0.05
    c.far_plane = 50.0
    pose = np.eye(4, dtype=np.float32)
    pose[2, 3] = z
    c.set_pose_row_major(pose)
    return c


def _populate_transmission_scene(r: simoptica.Renderer, transmission: float = 1.0):
    bg = simoptica.MaterialSpec()
    bg.base_color = [0.7, 0.5, 0.3, 1.0]
    bg.roughness = 0.6
    bg_m = r.create_material(bg)

    fg = simoptica.MaterialSpec()
    fg.base_color = [0.95, 0.98, 1.0, 1.0]
    fg.roughness = 0.03
    fg.ior = 1.45
    fg.transmission = transmission
    fg.attenuation_color = [0.7, 0.92, 0.98]
    fg.attenuation_distance = 0.8
    fg_m = r.create_material(fg)

    pos = np.array([[-3, -3, -1], [3, -3, -1], [3, 3, -1], [-3, 3, -1]], dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    nrm = np.array([[0, 0, 1]] * 4, dtype=np.float32)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float32)
    r.add_instance(r.add_mesh(pos, idx, nrm, uv, bg_m), np.eye(4, dtype=np.float32))

    # Full-screen glass slab directly in front of camera
    pos2 = np.array([[-3, -3, 0.5], [3, -3, 0.5], [3, 3, 0.5], [-3, 3, 0.5]], dtype=np.float32)
    inst_fg = r.add_instance(r.add_mesh(pos2, idx, nrm, uv, fg_m, dynamic=True), np.eye(4, dtype=np.float32))

    light = simoptica.LightSpec()
    light.type = simoptica.LightType.POINT
    light.position = [0.5, 1.0, 2.0]
    light.intensity = 22.0
    r.set_lights([light])
    return inst_fg


def test_m2_vvl_syncval_stress_suite():
    cfg = simoptica.RendererConfig()
    cfg.width = 160
    cfg.height = 120
    cfg.denoiser = simoptica.DenoiserMode.OFF
    cfg.enable_validation = _validation_enabled()
    cfg.enable_cuda_interop = False

    # 1. Rapid per-camera resize (sibling camera history MUST be preserved!)
    r = simoptica.Renderer(cfg)
    try:
        _populate_transmission_scene(r, transmission=0.0)
        budget = simoptica.RenderBudget()
        budget.direct_samples = 1
        budget.indirect_samples = 2
        budget.denoiser = simoptica.DenoiserMode.OFF

        cam_keep = _make_cam("keep", 160, 120)
        cam_var = _make_cam("var", 160, 120)
        r.render_views([cam_keep, cam_var], budget)
        assert r.camera_history_frames("keep") == 1
        assert r.camera_history_frames("var") == 1

        # Resize ONLY cam_var across multiple odd/even sizes
        for (w, h) in [(128, 96), (111, 77), (192, 108), (160, 120)]:
            r.render_views([cam_keep, _make_cam("var", w, h)], budget)
            assert r.camera_history_frames("var") == 1  # resized -> reset
        assert r.camera_history_frames("keep") == 5  # untouched sibling kept history!

        # 2. clear_scene() + full rebuild loop (including 100% full-screen 16-bounce transmission)
        for cycle in range(3):
            r.clear_scene()
            assert r.camera_history_frames("keep") == 0
            inst = _populate_transmission_scene(r, transmission=1.0)
            b16 = simoptica.RenderBudget()
            b16.direct_samples = 1
            b16.indirect_samples = 2
            b16.max_surface_index = 16
            b16.denoiser = simoptica.DenoiserMode.OFF

            # Pre-commit invalid submission must NOT corrupt state or prevent next render
            bad_cam = _make_cam("bad", 0, 120)
            with pytest.raises(ValueError):
                r.render_views([bad_cam], b16)

            # Full-screen 16-bounce transmission via async submit/collect & cancel churn
            t1 = r.submit_views([_make_cam("glass", 128, 96)], b16)
            r.cancel_pending()
            t2 = r.submit_views([_make_cam("glass", 128, 96)], b16)
            buf = [np.zeros((96, 128, 3), dtype=np.uint8)]
            r.collect_into(t2, buf, timeout_ms=5000)
            assert buf[0].mean() > 1.0

            # Transform update + render_views_into
            mat = np.eye(4, dtype=np.float32)
            mat[0, 3] = 0.05 * (cycle + 1)
            r.set_instance_transforms(np.array([inst], dtype=np.uint64), mat[None, :, :])
            r.render_views_into([_make_cam("glass", 128, 96)], b16, buf)

            # Submit async ticket, mutate CPU scene state while GPU renders, then clear_scene() while pending!
            _t_pend = r.submit_views([_make_cam("glass", 128, 96)], b16)
            assert r.has_pending_ticket
            mat2 = np.eye(4, dtype=np.float32)
            mat2[1, 3] = 0.02 * (cycle + 1)
            r.set_instance_transforms(np.array([inst], dtype=np.uint64), mat2[None, :, :])

        # Close with a live uncollected async ticket (_t_pend from final cycle) must drain GPU cleanly with 0 VVL errors
        assert r.has_pending_ticket

        if _validation_enabled():
            di = r.device_info()
            assert di.sync_validation_enabled
            assert di.validation_error_count == 0
    finally:
        r.close()

    # 3. Multi-session sequential + interleaved create/close under BackendRuntime reuse
    sessions = [simoptica.Renderer(cfg) for _ in range(2)]
    try:
        for idx, s in enumerate(sessions):
            _populate_transmission_scene(s, transmission=0.0)
            b = simoptica.RenderBudget()
            b.indirect_samples = 1
            b.denoiser = simoptica.DenoiserMode.OFF
            out = s.render_views([_make_cam(f"s{idx}", 96, 72)], b)["rgb"][0]
            assert out.mean() > 1.0
            if _validation_enabled():
                assert s.device_info().validation_error_count == 0
    finally:
        for s in sessions:
            s.close()
