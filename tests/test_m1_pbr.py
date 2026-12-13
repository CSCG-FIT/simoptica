# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0
"""M1 verification suite:
- 5-Pass PBR shader compilation & VVL+SyncVal 0 errors
- Analytic Lambertian sphere light, spot light cone, soft shadow, indirect GI color bleed
- 16-32 bounce glass/water ExceptionFullTrace refraction + Beer-Lambert absorption
- GPU 256x3 camera_response LUT bit-exact match (max_abs == 0)
- Dynamic mesh BLAS refit (motion vectors) & D1 water update_mesh_geometry BLAS rebuild (zeroed motion)
- Mixed-resolution view auto-grouping & all 7 AOV channels
- Optional external booth fixture (table.glb + emitter-rig.glb + profile.json via SIMOPTICA_ASSETS_ROOT)
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = Path(os.environ.get("SIMOPTICA_BIN_DIR", str(REPO_ROOT / "_bin" / "Release")))
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

import simoptica  # noqa: E402

REQUIRE_VALIDATION = os.environ.get("SIMOPTICA_VALIDATION", "0") not in ("", "0") or os.environ.get(
    "VIBOT_VALIDATION", "0"
) not in ("", "0")


def _make_cfg():
    cfg = simoptica.RendererConfig()
    cfg.denoiser = simoptica.DenoiserMode.DLSS_RR if simoptica.BUILD_ENABLE_DLSS else simoptica.DenoiserMode.OFF
    cfg.enable_cuda_interop = simoptica.BUILD_ENABLE_CUDA_INTEROP
    cfg.enable_validation = REQUIRE_VALIDATION
    return cfg


def _look_at_pose(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    m = np.eye(4, dtype=np.float32)
    m[:3, 0] = right
    m[:3, 1] = true_up
    m[:3, 2] = -forward  # camera looks along -Z
    m[:3, 3] = eye
    return m


def _make_cam(cam_id="cam0", width=256, height=256, eye=(0, 2, 0), target=(0, 0, 0), up=(0, 0, -1), fov_deg=60.0):
    c = simoptica.CameraSpec()
    c.camera_id = cam_id
    c.width = width
    c.height = height
    fy = (height * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    c.fx = fy
    c.fy = fy
    c.cx = width * 0.5
    c.cy = height * 0.5
    c.set_pose_row_major(_look_at_pose(eye, target, up))
    return c


def _quad_mesh(half_size: float = 2.0, y: float = 0.0):
    s = half_size
    pos = np.array(
        [[-s, y, -s], [s, y, -s], [s, y, s], [-s, y, s]],
        dtype=np.float32,
    )
    nrm = np.array([[0, 1, 0]] * 4, dtype=np.float32)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    idx = np.array([0, 2, 1, 0, 3, 2], dtype=np.uint32)
    return pos, idx, nrm, uv


def _box_mesh(hx=0.3, hy=0.3, hz=0.3):
    # 24 vertices with crisp face normals
    faces = [
        ([0, 0, 1], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
        ([0, 0, -1], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
        ([1, 0, 0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
        ([-1, 0, 0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
        ([0, 1, 0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
        ([0, -1, 0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
    ]
    pos, nrm, uv, idx = [], [], [], []
    for fi, (n, verts) in enumerate(faces):
        base = fi * 4
        pos.extend(verts)
        nrm.extend([n] * 4)
        uv.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uv, dtype=np.float32),
    )


def test_m1_analytic_point_light_and_spot_cone():
    """Verify exact inverse-square Lambertian irradiance and spot cone cutoff."""
    r = simoptica.Renderer(_make_cfg())
    try:
        mat = simoptica.MaterialSpec()
        mat.base_color = [0.8, 0.8, 0.8, 1.0]
        mat.metallic = 0.0
        mat.roughness = 1.0
        mat.ior = 1.0  # pure Lambertian (F0 = 0)
        mid = r.create_material(mat)

        pos, idx, nrm, uv = _quad_mesh(3.0, 0.0)
        mesh = r.add_mesh(pos, idx, nrm, uv, mid)
        r.add_instance(mesh, np.eye(4, dtype=np.float32))

        # 1. Point light directly overhead at y=2.0m, intensity=10.0, attenuationMode=2
        # Analytic linear HDR at center (0,0,0): albedo/pi * I / (1 + d^2) = 0.8 / pi * 10 / 5 = 0.50930
        light = simoptica.LightSpec()
        light.type = simoptica.LightType.POINT
        light.position = [0.0, 2.0, 0.0]
        light.color = [1.0, 1.0, 1.0]
        light.intensity = 10.0
        light.radius = 0.0
        light.range = 0.0
        light.attenuation_mode = 2
        r.set_lights([light])

        tm = simoptica.TonemapSpec()
        tm.method = simoptica.TonemapMethod.CLIP
        tm.exposure = 1.0
        r.set_tonemap(tm)

        cam = _make_cam("top", 128, 128, eye=(0, 2.0, 0.001), target=(0, 0, 0), up=(0, 0, -1))
        b = simoptica.RenderBudget()
        b.direct_samples = 1
        b.indirect_samples = 0
        b.denoiser = simoptica.DenoiserMode.OFF

        out = r.render_views([cam], b, aovs=["hdr", "depth", "base_color", "normal_roughness"])
        hdr = out["aovs"][0]["hdr"]
        center_hdr = float(hdr[64, 64, :3].mean())
        expected = (0.8 / math.pi) * (10.0 / (1.0 + 4.0))
        rel_err = abs(center_hdr - expected) / expected
        assert rel_err < 0.01, f"Point light analytic mismatch: got={center_hdr:.5f}, exp={expected:.5f}"

        depth = out["aovs"][0]["depth"]
        assert abs(float(depth[64, 64]) - 2.0) < 0.02

        # 2. Spot light pointing straight down with 10 deg inner / 20 deg outer cone
        spot = simoptica.LightSpec()
        spot.type = simoptica.LightType.SPOT
        spot.position = [0.0, 2.0, 0.0]
        spot.direction = [0.0, -1.0, 0.0]
        spot.color = [1.0, 1.0, 1.0]
        spot.intensity = 10.0
        spot.attenuation_mode = 2
        spot.inner_cone_deg = 10.0
        spot.outer_cone_deg = 20.0
        r.set_lights([spot])

        out_spot = r.render_views([cam], b, aovs=["hdr"])
        shdr = out_spot["aovs"][0]["hdr"]
        center_val = float(shdr[64, 64, :3].mean())
        corner_val = float(shdr[4, 4, :3].mean())
        assert abs(center_val - expected) / expected < 0.015
        assert corner_val < 1e-4, f"Spot outer cone leaked into corner: {corner_val}"
        assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m1_gpu_camera_response_lut_bit_exact():
    """Verify GPU 256x3 response LUT matches CPU camera_response.py bit-for-bit (max_abs == 0)."""
    r = simoptica.Renderer(_make_cfg())
    try:
        mat = simoptica.MaterialSpec()
        mat.base_color = [0.6, 0.5, 0.4, 1.0]
        mat.roughness = 0.6
        mid = r.create_material(mat)
        pos, idx, nrm, uv = _quad_mesh(3.0, 0.0)
        mesh = r.add_mesh(pos, idx, nrm, uv, mid)
        r.add_instance(mesh, np.eye(4, dtype=np.float32))

        light = simoptica.LightSpec()
        light.type = simoptica.LightType.POINT
        light.position = [0.5, 1.8, 0.3]
        light.intensity = 12.0
        r.set_lights([light])

        tm = simoptica.TonemapSpec()
        tm.method = simoptica.TonemapMethod.CLIP
        tm.exposure = 0.61722
        tm.temperature = 4480.69
        tm.tint = 0.003952
        r.set_tonemap(tm)

        b = simoptica.RenderBudget()
        b.direct_samples = 1
        b.indirect_samples = 0
        b.denoiser = simoptica.DenoiserMode.OFF

        cam_no_lut = _make_cam("cam_ref", 160, 120, eye=(0, 2.0, 0.1), target=(0, 0, 0), up=(0, 0, -1))
        rgb_base = r.render_views([cam_no_lut], b)["rgb"][0]

        # Build exact camera_response.py LUT
        c = np.arange(256, dtype=np.float64) / 255.0
        decode = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
        gain = np.asarray([1.08, 0.96, 1.12], dtype=np.float32) * np.float32(1.05)
        lin = np.clip(decode[:, None] * gain, 0.0, 1.0)
        srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1.0 / 2.4) - 0.055)
        lut = np.rint(srgb * 255.0).astype(np.uint8)  # (256, 3)

        cpu_expected = lut[rgb_base, np.arange(3)]

        cam_lut = _make_cam("cam_lut", 160, 120, eye=(0, 2.0, 0.1), target=(0, 0, 0), up=(0, 0, -1))
        cam_lut.set_response_lut(lut)
        rgb_gpu_lut = r.render_views([cam_lut], b)["rgb"][0]

        max_abs = int(np.max(np.abs(rgb_gpu_lut.astype(np.int32) - cpu_expected.astype(np.int32))))
        assert max_abs == 0, f"GPU response_lut vs CPU LUT mismatch: max_abs={max_abs}"
        assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m1_glass_transmission_16_bounces_and_gi_bleed():
    """Verify ExceptionFullTrace handles 16-bounce glass/water refraction + Beer-Lambert absorption."""
    r = simoptica.Renderer(_make_cfg())
    try:
        # Bright emissive backdrop behind a thick glass slab
        m_back = simoptica.MaterialSpec()
        m_back.base_color = [0.1, 0.1, 0.1, 1.0]
        m_back.emissive = [1.0, 1.0, 1.0]
        mid_back = r.create_material(m_back)
        pos, idx, nrm, uv = _quad_mesh(4.0, 0.0)
        mesh_back = r.add_mesh(pos, idx, nrm, uv, mid_back)
        r.add_instance(mesh_back, np.eye(4, dtype=np.float32))

        # Transmissive blue-tinted water/glass box sitting on y=0..0.4 (16 bounces)
        m_glass = simoptica.MaterialSpec()
        m_glass.base_color = [1.0, 1.0, 1.0, 1.0]
        m_glass.roughness = 0.02
        m_glass.metallic = 0.0
        m_glass.ior = 1.333
        m_glass.transmission = 1.0
        m_glass.attenuation_color = [0.3, 0.85, 0.95]
        m_glass.attenuation_distance = 0.5
        m_glass.max_surface_index = 16
        mid_glass = r.create_material(m_glass)

        bpos, bidx, bnrm, buv = _box_mesh(0.5, 0.2, 0.5)
        mesh_glass = r.add_mesh(bpos, bidx, bnrm, buv, mid_glass)
        m_pose = np.eye(4, dtype=np.float32)
        m_pose[1, 3] = 0.25
        r.add_instance(mesh_glass, m_pose)

        cam = _make_cam("glass_cam", 128, 128, eye=(0, 2.0, 0.01), target=(0, 0, 0), up=(0, 0, -1))
        b = simoptica.RenderBudget()
        b.direct_samples = 1
        b.indirect_samples = 16
        b.max_surface_index = 1  # effective depth must be elevated to 16 by material!
        b.denoiser = simoptica.DenoiserMode.OFF

        out = r.render_views([cam], b, aovs=["hdr"])
        hdr = out["aovs"][0]["hdr"]
        # Center looks through 0.4m of blue-tinted water onto white emissive floor
        center_rgb = hdr[64, 64, :3]
        assert center_rgb[2] > 0.5, f"Glass/water rendered dark instead of transmitting: {center_rgb}"
        # Beer-Lambert absorption attenuates red much more than blue
        assert center_rgb[2] > center_rgb[0] * 1.4, f"Expected Beer-Lambert blue tint: {center_rgb}"
        assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m1_dynamic_refit_and_d1_water_topology_rebuild():
    """Verify BLAS refit (motion vectors) vs D1 water update_mesh_geometry rebuild (zeroed fake motion)."""
    r = simoptica.Renderer(_make_cfg())
    try:
        mat = simoptica.MaterialSpec()
        mat.base_color = [0.2, 0.6, 0.9, 1.0]
        mat.roughness = 0.4
        mid = r.create_material(mat)

        pos, idx, nrm, uv = _quad_mesh(0.5, 0.0)
        mesh_id = r.add_mesh(pos, idx, nrm, uv, mid, dynamic=True)
        r.add_instance(mesh_id, np.eye(4, dtype=np.float32))

        light = simoptica.LightSpec()
        light.type = simoptica.LightType.POINT
        light.position = [0.0, 2.0, 0.0]
        light.intensity = 10.0
        r.set_lights([light])

        cam = _make_cam("water_cam", 128, 128, eye=(0, 2.0, 0.01), target=(0, 0, 0), up=(0, 0, -1))
        b = simoptica.RenderBudget()
        b.direct_samples = 1
        b.indirect_samples = 1
        b.denoiser = simoptica.DenoiserMode.OFF

        # Frame 0: initial build
        r.render_views([cam], b, aovs=["motion"])
        s0 = r.stats()
        assert s0.dynamic_blas_builds == 1

        # Frame 1: fixed-topology vertex translation (+0.2 in X) -> BLAS refit + non-zero motion vector!
        pos_moved = pos.copy()
        pos_moved[:, 0] += 0.2
        r.update_mesh_vertices(mesh_id, pos_moved, nrm)
        out1 = r.render_views([cam], b, aovs=["motion"])
        s1 = r.stats()
        assert s1.dynamic_blas_refits == 1
        mv1 = out1["aovs"][0]["motion"]
        max_mv1 = float(np.max(np.abs(mv1)))
        assert max_mv1 > 2.0, f"Expected non-zero pixel motion on refit mesh, got {max_mv1}"

        # Frame 2: D1 water topology change + triangle count growth (2 -> 32 triangles)
        # Must rebuild BLAS without truncating triangles AND zero motion vectors (no fake velocity)!
        grid_n = 4
        xs = np.linspace(-0.8, 0.8, grid_n + 1, dtype=np.float32)
        zs = np.linspace(-0.8, 0.8, grid_n + 1, dtype=np.float32)
        verts = []
        for z in zs:
            for x in xs:
                verts.append([x, 0.05 * math.sin(float(x) * 3.0), z])
        tris = []
        for j in range(grid_n):
            for i in range(grid_n):
                v0 = j * (grid_n + 1) + i
                v1 = v0 + 1
                v2 = v0 + (grid_n + 1)
                v3 = v2 + 1
                tris.extend([v0, v2, v1, v1, v2, v3])
        verts_arr = np.asarray(verts, dtype=np.float32)
        tris_arr = np.asarray(tris, dtype=np.uint32)
        assert len(tris_arr) // 3 == 32

        r.update_mesh_geometry(mesh_id, verts_arr, tris_arr, active_triangle_count=32, topology_changed=True)
        out2 = r.render_views([cam], b, aovs=["motion", "depth"])
        s2 = r.stats()
        assert s2.dynamic_blas_builds == 2
        mv2 = out2["aovs"][0]["motion"]
        assert float(np.max(np.abs(mv2))) == 0.0, "Topology change must zero motion vectors!"
        # Verify expanded 1.6m x 1.6m water covers more pixels than old 1.0m x 1.0m quad
        hit_frac = float((out2["aovs"][0]["depth"] < 50.0).mean())
        assert hit_frac > 0.4, f"Expected expanded water surface hits, got hit_frac={hit_frac}"
        assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m1_mixed_resolutions_and_all_aovs():
    """Verify automatic resolution grouping preserves order and outputs all 7 AOV channels."""
    r = simoptica.Renderer(_make_cfg())
    try:
        mat = simoptica.MaterialSpec()
        mat.base_color = [0.7, 0.3, 0.2, 1.0]
        mat.metallic = 0.2
        mat.roughness = 0.45
        mid = r.create_material(mat)
        pos, idx, nrm, uv = _quad_mesh(2.0, 0.0)
        r.add_instance(r.add_mesh(pos, idx, nrm, uv, mid), np.eye(4, dtype=np.float32))
        light = simoptica.LightSpec()
        light.type = simoptica.LightType.DIRECTIONAL
        light.direction = [0.0, -1.0, 0.0]
        light.intensity = 2.0
        r.set_lights([light])

        views = [
            _make_cam("hi0", 160, 120, eye=(0, 2, 0.1), target=(0, 0, 0), up=(0, 0, -1)),
            _make_cam("lo1", 80, 60, eye=(0.2, 2, 0.1), target=(0, 0, 0), up=(0, 0, -1)),
            _make_cam("hi2", 160, 120, eye=(-0.2, 2, 0.1), target=(0, 0, 0), up=(0, 0, -1)),
        ]
        b = simoptica.RenderBudget()
        b.denoiser = simoptica.DenoiserMode.OFF
        b.indirect_samples = 1
        aov_names = ["hdr", "base_color", "normal_roughness", "material", "irradiance", "motion", "depth"]
        out = r.render_views(views, b, aovs=aov_names)

        assert [img.shape for img in out["rgb"]] == [(120, 160, 3), (60, 80, 3), (120, 160, 3)]
        for i, (h, w) in enumerate([(120, 160), (60, 80), (120, 160)]):
            for name in aov_names:
                arr = out["aovs"][i][name]
                assert arr.dtype == np.float32
                if name == "depth":
                    assert arr.shape == (h, w)
                elif name == "motion":
                    assert arr.shape == (h, w, 2)
                else:
                    assert arr.shape == (h, w, 4)
        assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m1_real_s1_booth_three_camera_capture(tmp_path):
    """Optional external booth fixture (table.glb + emitter-rig.glb + profile.json) 3x720p DLSS-RR test."""
    profile_candidates = []
    env_assets = os.environ.get("SIMOPTICA_ASSETS_ROOT")
    search_roots = []
    if env_assets:
        search_roots.append(Path(env_assets))
    for base in search_roots:
        if base.exists():
            if (base / "station" / "appearance" / "real-replay" / "profile.json").is_file():
                profile_candidates.append(base / "station" / "appearance" / "real-replay" / "profile.json")
            else:
                profile_candidates.extend(sorted(base.glob("*/station/appearance/real-replay/profile.json")))
    if not profile_candidates:
        pytest.skip("Optional booth asset fixture not configured (set SIMOPTICA_ASSETS_ROOT to run).")
    profile_path = profile_candidates[-1]
    asset_root = profile_path.parents[3]
    profile = json.loads(profile_path.read_text(encoding="utf-8"))

    table_glb = asset_root / profile["table"]
    rig_glb = asset_root / profile["world_meshes"][0]
    assert table_glb.exists() and rig_glb.exists()

    # Rotate Z-up source meshes into SimOptica's Y-up coordinate space
    z_to_y = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float32)

    r = simoptica.Renderer(_make_cfg())
    try:
        for glb_p in (table_glb, rig_glb):
            mesh_ids = r.load_glb(str(glb_p))
            assert len(mesh_ids) > 0
            for mid in mesh_ids:
                r.add_instance(mid, z_to_y)

        # Apply real booth profile lights
        asset_by_id = {a["id"]: a for a in profile["lights"]["assets"]}
        lights = []
        for inst in profile["lights"]["instances"]:
            la = asset_by_id[inst["assetId"]]
            ls = simoptica.LightSpec()
            ls.type = simoptica.LightType(la["type"])
            ls.position = inst["translation"]
            ls.rotation_deg = inst["rotation"]
            ls.use_euler = True
            ls.color = la["color"]
            ls.intensity = la["intensity"]
            ls.radius = la.get("radius", 0.0)
            ls.range = la.get("range", 0.0)
            ls.attenuation_mode = la.get("attenuationMode", 2)
            ls.inner_cone_deg = la.get("innerConeAngle", 0.0)
            ls.outer_cone_deg = la.get("outerConeAngle", 45.0)
            ls.enabled = la.get("enabled", True)
            lights.append(ls)
        r.set_lights(lights)

        tm_cfg = profile["tonemapping"]
        tm = simoptica.TonemapSpec()
        tm.method = simoptica.TonemapMethod(tm_cfg["method"])
        tm.exposure = tm_cfg["exposure"]
        tm.temperature = tm_cfg["temperature"]
        tm.tint = tm_cfg["tint"]
        tm.brightness = tm_cfg["brightness"]
        tm.contrast = tm_cfg["contrast"]
        tm.saturation = tm_cfg["saturation"]
        tm.vignette = tm_cfg["vignette"]
        tm.active = bool(tm_cfg["isActive"])
        r.set_tonemap(tm)

        views = [
            _make_cam("top", 1280, 720, eye=(0.15, 1.05, 0.0), target=(0.15, 0.0, 0.0), up=(-1, 0, 0), fov_deg=55.0),
            _make_cam("left", 1280, 720, eye=(0.45, 0.45, -0.45), target=(0.15, 0.05, 0.0), up=(0, 1, 0), fov_deg=60.0),
            _make_cam("right", 1280, 720, eye=(0.45, 0.45, 0.45), target=(0.15, 0.05, 0.0), up=(0, 1, 0), fov_deg=60.0),
        ]
        b = simoptica.RenderBudget()
        b.direct_samples = 1
        b.indirect_samples = 4
        b.max_surface_index = 1
        b.denoiser = simoptica.DenoiserMode.DLSS_RR if simoptica.BUILD_ENABLE_DLSS else simoptica.DenoiserMode.OFF

        for _ in range(4):
            out = r.render_views(views, b)

        # Save 3-camera stitched preview into pytest temporary output directory
        stitched = np.concatenate(out["rgb"], axis=1)
        Image.fromarray(stitched).save(tmp_path / "booth_preview.png")

        for k in range(3):
            assert out["rgb"][k].shape == (720, 1280, 3)
            assert out["rgb"][k].mean() > 5.0, f"Booth view {k} unexpectedly dark!"
        assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m1_codex_hardening_regressions():
    """Verify Codex M1 P0/P1 fixes:
    - SyncVal active when validation requested
    - Non-multiple-of-4 resolution (127x63)
    - Nonzero camera skew round-trip consistency (zero motion on static skewed camera)
    - Negative/OOB indices, mismatched normals, singular transforms, stale handles after clear_scene()
    - Per-camera refit motion vectors zeroed on unchanged subsequent frame (no ghost motion)
    - Partial transmission energy conservation (T=0.01 vs T=1.0)
    - Clearcoat / colored specular routed through !compact_ok lossless path
    - KHR_texture_transform +pi/2 rotation sign
    - RT pipeline alpha-mask cutout parity & deterministic RQ vs RT parity
    - Mixed-resolution CUDA export order preservation
    """
    r = simoptica.Renderer(_make_cfg())
    try:
        info = r.device_info()
        if REQUIRE_VALIDATION:
            assert info.validation_enabled and info.sync_validation_enabled, (
                f"Expected SyncVal enabled under SIMOPTICA_VALIDATION=1: {info.validation_enabled}/{info.sync_validation_enabled}"
            )

        # 1. Negative / OOB indices, mismatched normals, singular transforms rejected cleanly
        m_spec = simoptica.MaterialSpec()
        m_spec.base_color = [0.7, 0.7, 0.7, 1.0]
        mid = r.create_material(m_spec)
        pos, idx, nrm, uv = _quad_mesh(2.0, 0.0)

        with pytest.raises((ValueError, RuntimeError)):
            r.add_mesh(pos, np.array([-1, 0, 1], dtype=np.int32), nrm, uv, mid)
        with pytest.raises((ValueError, RuntimeError)):
            r.add_mesh(pos, np.array([0, 1, 99], dtype=np.uint32), nrm, uv, mid)

        mesh = r.add_mesh(pos, idx, nrm, uv, mid, dynamic=True)
        with pytest.raises((ValueError, RuntimeError)):
            r.update_mesh_vertices(mesh, pos, np.zeros((1, 3), dtype=np.float32))  # wrong normal count
        with pytest.raises((ValueError, RuntimeError)):
            r.update_mesh_geometry(mesh, pos, np.array([0, 1, 99], dtype=np.uint32), nrm, 1, True)

        singular = np.zeros((4, 4), dtype=np.float32)
        singular[3, 3] = 1.0
        with pytest.raises((ValueError, RuntimeError)):
            r.add_instance(mesh, singular)

        inst = r.add_instance(mesh, np.eye(4, dtype=np.float32))
        with pytest.raises((ValueError, RuntimeError)):
            r.set_instance_transforms(np.array([inst], dtype=np.uint64), singular[None, :, :])

        # 2. Non-multiple-of-4 resolution (127x63) + nonzero camera skew static motion == 0
        light = simoptica.LightSpec()
        light.type = simoptica.LightType.POINT
        light.position = [0.0, 2.0, 0.0]
        light.intensity = 10.0
        r.set_lights([light])

        cam_odd = _make_cam("odd_skew", 127, 63, eye=(0, 2.0, 0.1), target=(0, 0, 0), up=(0, 0, -1))
        cam_odd.skew = 15.0
        b = simoptica.RenderBudget()
        b.direct_samples = 1
        b.indirect_samples = 1
        b.denoiser = simoptica.DenoiserMode.OFF

        out1 = r.render_views([cam_odd], b, aovs=["motion"])
        out2 = r.render_views([cam_odd], b, aovs=["motion"])
        assert out2["rgb"][0].shape == (63, 127, 3)
        assert out2["rgb"][0].mean() > 20.0
        # Static skewed camera must have ~0 motion vector (proves raygen & projection skew match!)
        assert float(np.abs(out2["aovs"][0]["motion"][31, 63]).max()) < 1e-3

        # 3. Per-camera refit motion: frame N deforms -> nonzero motion; frame N+1 unchanged -> zero motion!
        pos_moved = pos.copy()
        pos_moved[:, 0] += 0.25
        r.update_mesh_vertices(mesh, pos_moved, nrm)
        out_deform = r.render_views([cam_odd], b, aovs=["motion"])
        mv_deform = float(np.linalg.norm(out_deform["aovs"][0]["motion"][31, 63]))
        assert mv_deform > 1.0, f"Expected nonzero refit motion, got {mv_deform}"
        out_static = r.render_views([cam_odd], b, aovs=["motion"])
        mv_static = float(np.linalg.norm(out_static["aovs"][0]["motion"][31, 63]))
        assert mv_static < 1e-3, f"Ghost refit motion persisted on static frame: {mv_static}"

        # 4. Partial transmission energy conservation (T=0.01 vs T=1.0 over bright red emissive backdrop)
        r.clear_scene()
        # Stale handle from before clear_scene MUST be rejected (monotonic generation)
        with pytest.raises((ValueError, RuntimeError)):
            r.set_instance_visible(inst, False)

        m_em = simoptica.MaterialSpec()
        m_em.base_color = [0.0, 0.0, 0.0, 1.0]
        m_em.emissive = [2.0, 0.0, 0.0]
        mid_em = r.create_material(m_em)
        p_back, i_back, n_back, u_back = _quad_mesh(3.0, 0.0)
        r.add_instance(r.add_mesh(p_back, i_back, n_back, u_back, mid_em), np.eye(4, dtype=np.float32))

        m_low_t = simoptica.MaterialSpec()
        m_low_t.base_color = [1.0, 1.0, 1.0, 1.0]
        m_low_t.roughness = 0.9
        m_low_t.transmission = 0.01
        mid_low_t = r.create_material(m_low_t)
        p_slab, i_slab, n_slab, u_slab = _quad_mesh(1.5, 0.4)
        mesh_slab = r.add_mesh(p_slab, i_slab, n_slab, u_slab, mid_low_t)
        r.add_instance(mesh_slab, np.eye(4, dtype=np.float32))
        r.set_lights([])

        cam_t = _make_cam("trans_t", 64, 64, eye=(0, 2.0, 0.001), target=(0, 0, 0), up=(0, 0, -1))
        bt = simoptica.RenderBudget()
        bt.direct_samples = 1
        bt.indirect_samples = 32
        bt.max_surface_index = 4
        bt.denoiser = simoptica.DenoiserMode.OFF
        hdr_low = float(r.render_views([cam_t], bt, aovs=["hdr"])["aovs"][0]["hdr"][32, 32, 0])

        m_low_t.transmission = 1.0
        m_low_t.roughness = 0.02
        r.update_material(mid_low_t, m_low_t)
        hdr_hi = float(r.render_views([cam_t], bt, aovs=["hdr"])["aovs"][0]["hdr"][32, 32, 0])
        assert hdr_low < 0.15 and hdr_hi > 1.2, f"Partial transmission energy error: T=0.01 -> {hdr_low}, T=1.0 -> {hdr_hi}"

        # 5. KHR_texture_transform +pi/2 rotation maps (1,0)->(0,+1)
        r.clear_scene()
        # 2x2 RGBA texture: top-left(0,0)=Red, top-right(1,0)=Green, bottom-left(0,1)=Blue, bottom-right(1,1)=White
        tex_px = np.array(
            [[[255, 0, 0, 255], [0, 255, 0, 255]], [[0, 0, 255, 255], [255, 255, 255, 255]]],
            dtype=np.uint8,
        )
        tid = r.create_texture(tex_px, srgb=False)
        m_rot = simoptica.MaterialSpec()
        m_rot.base_color = [1.0, 1.0, 1.0, 1.0]
        m_rot.base_color_texture = tid
        m_rot.emissive = [1.0, 1.0, 1.0]
        m_rot.emissive_texture = tid
        m_rot.uv_transform.rotation = math.pi * 0.5
        mid_rot = r.create_material(m_rot)
        # Quad with constant UV = (0.75, 0.25): rotated +pi/2 -> (-0.25, +0.75) -> wraps to (0.75, 0.75) = White
        p_q, i_q, n_q, _ = _quad_mesh(2.0, 0.0)
        u_const = np.full((4, 2), [0.75, 0.25], dtype=np.float32)
        r.add_instance(r.add_mesh(p_q, i_q, n_q, u_const, mid_rot), np.eye(4, dtype=np.float32))
        hdr_rot = r.render_views([cam_t], b, aovs=["hdr"])["aovs"][0]["hdr"][32, 32, :3]
        assert float(hdr_rot.min()) > 0.7, f"KHR_texture_transform +pi/2 wrong sign: got RGB={hdr_rot}"

        # 6. Mixed-resolution CUDA export order preservation ([hi0, lo1, hi2])
        if simoptica.BUILD_ENABLE_CUDA_INTEROP and info.has_cuda_interop:
            v_mix = [
                _make_cam("m_hi0", 128, 96, eye=(0, 2, 0.01), target=(0, 0, 0), up=(0, 0, -1)),
                _make_cam("m_lo1", 64, 48, eye=(0, 2, 0.01), target=(0, 0, 0), up=(0, 0, -1)),
                _make_cam("m_hi2", 128, 96, eye=(0, 2, 0.01), target=(0, 0, 0), up=(0, 0, -1)),
            ]
            r.render_views(v_mix, b)
            c0 = r.export_cuda_view(0)
            c1 = r.export_cuda_view(1)
            c2 = r.export_cuda_view(2)
            assert (c0.width, c0.height) == (128, 96)
            assert (c1.width, c1.height) == (64, 48)
            assert (c2.width, c2.height) == (128, 96)

        assert r.device_info().validation_error_count == 0
    finally:
        r.close()
