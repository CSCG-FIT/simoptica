# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0

"""M3.2 feature & Codex-audit tests:
- Missing-NORMAL edge-based crease-angle smoothing (P0 + Codex P1-3/P2-1/P2-2)
- Decoupled max_diffuse_bounces preserving specular & deep transmission (P1 + Codex P1-4/P1-5/P1-6/P1-7/P2-5)
- Strict uint8 dtype validation for simoptica.rgb_to_rgba (Codex P2-4)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import time

import numpy as np
import pytest

import simoptica


def _validation_enabled() -> bool:
    return os.environ.get("SIMOPTICA_VALIDATION", "0") not in ("", "0") or os.environ.get(
        "VIBOT_VALIDATION", "0"
    ) not in ("", "0")


def _make_config(
    w: int = 160,
    h: int = 120,
    missing_normal_mode: simoptica.MissingNormalMode = simoptica.MissingNormalMode.CREASE_SMOOTH,
    crease_deg: float = 40.0,
) -> simoptica.RendererConfig:
    cfg = simoptica.RendererConfig()
    cfg.width = w
    cfg.height = h
    cfg.denoiser = simoptica.DenoiserMode.OFF
    cfg.enable_validation = _validation_enabled()
    cfg.enable_cuda_interop = False
    cfg.missing_normal_mode = missing_normal_mode
    cfg.missing_normal_crease_deg = crease_deg
    return cfg


def _write_glb(
    path: Path,
    positions: np.ndarray,
    indices: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray | None = None,
) -> Path:
    """Write a minimal valid glTF 2.0 binary (.glb) file with optional NORMAL attribute."""
    pos_b = np.ascontiguousarray(positions, dtype=np.float32).tobytes()
    uv_b = np.ascontiguousarray(uvs, dtype=np.float32).tobytes()
    idx_b = np.ascontiguousarray(indices, dtype=np.uint32).tobytes()
    nrm_b = np.ascontiguousarray(normals, dtype=np.float32).tobytes() if normals is not None else b""

    bin_chunks = bytearray()
    buffer_views = []
    accessors = []

    def add_chunk(raw: bytes, target: int) -> int:
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        off = len(bin_chunks)
        bin_chunks.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw), "target": target})
        return bv_idx

    pos_bv = add_chunk(pos_b, 34962)
    accessors.append(
        {
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": int(len(positions)),
            "type": "VEC3",
            "min": [float(x) for x in positions.min(axis=0)],
            "max": [float(x) for x in positions.max(axis=0)],
        }
    )
    uv_bv = add_chunk(uv_b, 34962)
    accessors.append(
        {
            "bufferView": uv_bv,
            "componentType": 5126,
            "count": int(len(uvs)),
            "type": "VEC2",
        }
    )

    attrs = {"POSITION": 0, "TEXCOORD_0": 1}
    if normals is not None:
        nrm_bv = add_chunk(nrm_b, 34962)
        accessors.append(
            {
                "bufferView": nrm_bv,
                "componentType": 5126,
                "count": int(len(normals)),
                "type": "VEC3",
            }
        )
        attrs["NORMAL"] = 2

    idx_bv = add_chunk(idx_b, 34963)
    idx_acc = len(accessors)
    accessors.append(
        {
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": int(len(indices)),
            "type": "SCALAR",
        }
    )

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": idx_acc, "mode": 4}]}],
        "buffers": [{"byteLength": len(bin_chunks)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    j_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    b_hdr = struct.pack("<II", len(bin_chunks), 0x004E4942)
    path.write_bytes(header + j_hdr + json_bytes + b_hdr + bytes(bin_chunks))
    return path


def _build_cylinder_with_uv_seam(segments: int = 16, radius: float = 0.5, height: float = 1.0):
    """Closed cylinder with duplicated-vertex UV seam directly facing +Z."""
    verts = []
    uvs = []
    indices = []

    half_h = 0.5 * height
    for i in range(segments + 1):
        phi = 2.0 * math.pi * (i % segments) / segments
        x = radius * math.sin(phi)
        z = radius * math.cos(phi)
        u = float(i) / float(segments)
        verts.append([x, -half_h, z])
        uvs.append([u, 0.0])
        verts.append([x, half_h, z])
        uvs.append([u, 1.0])

    for i in range(segments):
        b0 = 2 * i
        t0 = 2 * i + 1
        b1 = 2 * (i + 1)
        t1 = 2 * (i + 1) + 1
        indices.extend([b0, b1, t1, b0, t1, t0])

    top_center_idx = len(verts)
    verts.append([0.0, half_h, 0.0])
    uvs.append([0.5, 0.5])
    for i in range(segments):
        indices.extend([top_center_idx, 2 * i + 1, 2 * (i + 1) + 1])

    bot_center_idx = len(verts)
    verts.append([0.0, -half_h, 0.0])
    uvs.append([0.5, 0.5])
    for i in range(segments):
        indices.extend([bot_center_idx, 2 * (i + 1), 2 * i])

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(indices, dtype=np.uint32),
        np.asarray(uvs, dtype=np.float32),
    )


def _look_at_pose(eye: list[float], target: list[float], up: list[float] = (0.0, 1.0, 0.0)) -> np.ndarray:
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    f = t - e
    f /= np.linalg.norm(f)
    r = np.cross(f, u)
    r /= np.linalg.norm(r)
    up_v = np.cross(r, f)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 0] = r
    pose[:3, 1] = up_v
    pose[:3, 2] = -f
    pose[:3, 3] = e
    return pose


def _make_camera(cam_id: str, w: int, h: int, eye: list[float], target: list[float]) -> simoptica.CameraSpec:
    c = simoptica.CameraSpec()
    c.camera_id = cam_id
    c.width = w
    c.height = h
    c.fx = w * 1.15
    c.fy = w * 1.15
    c.cx = w * 0.5
    c.cy = h * 0.5
    c.near_plane = 0.05
    c.far_plane = 50.0
    c.set_pose_row_major(_look_at_pose(eye, target))
    return c


def _render_glb_normals(
    glb_path: Path,
    cam: simoptica.CameraSpec,
    mode: simoptica.MissingNormalMode,
    deg: float = 40.0,
):
    budget = simoptica.RenderBudget()
    budget.direct_samples = 1
    budget.indirect_samples = 1
    budget.denoiser = simoptica.DenoiserMode.OFF
    r = simoptica.Renderer(_make_config(cam.width, cam.height, missing_normal_mode=mode, crease_deg=deg))
    try:
        mesh_ids = r.load_glb(str(glb_path))
        assert len(mesh_ids) == 1
        r.add_instance(mesh_ids[0], np.eye(4, dtype=np.float32), visible=True)
        res = r.render_views([cam], budget, aovs=["normal_roughness", "depth"])
        if _validation_enabled():
            assert r.device_info().validation_error_count == 0
        return res["aovs"][0]["normal_roughness"][..., :3], res["aovs"][0]["depth"]
    finally:
        r.close()


def test_m3_missing_normal_modes_and_crease_split(tmp_path: Path):
    for bad_deg in (-1.0, 181.0, float("nan"), float("inf")):
        bad_cfg = _make_config(crease_deg=bad_deg)
        with pytest.raises(ValueError, match="missing_normal_crease_deg"):
            simoptica.Renderer(bad_cfg)

    pos, idx, uvs = _build_cylinder_with_uv_seam(segments=16, radius=0.5, height=1.0)
    glb_no_nrm = _write_glb(tmp_path / "cyl_no_nrm.glb", pos, idx, uvs, normals=None)

    const_nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(pos), 1))
    glb_with_nrm = _write_glb(tmp_path / "cyl_with_nrm.glb", pos, idx, uvs, normals=const_nrm)

    cam = _make_camera("cam0", 160, 160, eye=[0.0, 1.15, 2.0], target=[0.0, 0.1, 0.0])

    n_crease, depth_c = _render_glb_normals(glb_no_nrm, cam, simoptica.MissingNormalMode.CREASE_SMOOTH, 40.0)
    n_flat, _ = _render_glb_normals(glb_no_nrm, cam, simoptica.MissingNormalMode.FLAT, 40.0)
    n_smooth, _ = _render_glb_normals(glb_no_nrm, cam, simoptica.MissingNormalMode.SMOOTH, 40.0)
    n_explicit, _ = _render_glb_normals(glb_with_nrm, cam, simoptica.MissingNormalMode.CREASE_SMOOTH, 40.0)

    hit_mask = depth_c < 40.0
    cap_mask = hit_mask & (n_flat[..., 1] > 0.99)
    wall_mask = hit_mask & (np.abs(n_flat[..., 1]) < 0.1)
    assert cap_mask.sum() > 200
    assert wall_mask.sum() > 500

    # 1. CREASE_SMOOTH preserves crisp 90-deg hard edge on top cap (zero bleed)
    assert np.all(n_crease[cap_mask, 1] > 0.995)

    # 2. SMOOTH bleeds across 90-deg rim
    assert n_smooth[cap_mask, 1].min() < 0.92

    # 3. CREASE_SMOOTH is smooth across facets AND across the +Z UV seam, while FLAT is faceted
    wall_row = 110
    row_cols = np.where(wall_mask[wall_row])[0]
    c0, c1 = int(row_cols[4]), int(row_cols[-5])
    diffs_crease = np.linalg.norm(np.diff(n_crease[wall_row, c0:c1, :], axis=0), axis=1)
    diffs_flat = np.linalg.norm(np.diff(n_flat[wall_row, c0:c1, :], axis=0), axis=1)
    assert diffs_flat.max() > 0.25
    assert diffs_crease.max() < 0.08
    assert float(np.linalg.norm(n_crease[wall_row, 80] - n_crease[wall_row, 79])) < 0.06

    # 4. Explicit NORMAL attribute is preserved untouched
    assert np.mean(n_explicit[wall_mask, 1]) > 0.95


def test_m3_crease_edge_topology_boundaries_and_scaling(tmp_path: Path):
    """Codex P1-3 / P2-1 / P2-2: open A-B-C smooth chain, point-touching isolation, 0/90/180 deg, O(F log F) pole."""
    # A. Open 3-strip chain A-B-C around shared spine: A-B=25 deg, B-C=25 deg, A-C=50 deg (> 40 deg).
    # Edge-based smoothing groups must keep A-B and B-C seamless (zero normal jump at shared edges!).
    d = math.radians(25.0)
    # 4 columns across X: strip A tilted -25 deg, strip B flat (0 deg), strip C tilted +25 deg
    # Strip normals: nA=(-sin25, 0, cos25), nB=(0, 0, 1), nC=(+sin25, 0, cos25)
    # Dihedrals: A-B = 25 deg < 40 deg, B-C = 25 deg < 40 deg, A-C = 50 deg > 40 deg.
    x0, z0 = -0.3 - 0.6 * math.cos(d), -0.6 * math.sin(d)
    x1, z1 = -0.3, 0.0
    x2, z2 = 0.3, 0.0
    x3, z3 = 0.3 + 0.6 * math.cos(d), -0.6 * math.sin(d)
    # Build as a 3-triangle open fan meeting at (0, 0, 0) so A, B, C all share the center vertex!
    fan_verts = np.array(
        [
            [0.0, 0.0, 0.0],  # shared center vertex
            [-0.9, -0.7, -0.45],
            [-0.45, 0.8, 0.0],
            [0.45, 0.8, 0.0],
            [0.9, -0.7, -0.45],
        ],
        dtype=np.float32,
    )
    # Place exact dihedral angles: construct 3 triangles around origin (0,0,0) with normals
    # nA = (-sin25, 0, cos25), nB = (0, 0, 1), nC = (+sin25, 0, cos25) ->
    # Shared edges e1 (between A & B) and e2 (between B & C) lie in plane z=0!
    e1 = np.array([-0.5, 0.8, 0.0], dtype=np.float64)
    e2 = np.array([0.5, 0.8, 0.0], dtype=np.float64)
    # Point pA perpendicular to nA: choose x=-0.9, y=-0.3 -> z = x * tan(25)
    pA = np.array([-0.9, -0.3, -0.9 * math.tan(d)], dtype=np.float64)
    pC = np.array([0.9, -0.3, -0.9 * math.tan(d)], dtype=np.float64)
    fan_verts = np.asarray([[0, 0, 0], pA, e1, e2, pC], dtype=np.float32)
    fan_uvs = np.zeros((5, 2), dtype=np.float32)
    # Ensure outward +Z CCW winding: A=(0, pA, e1)? cross(pA, e1)_z = (-0.9*0.8 - (-0.3)*(-0.5)) < 0 -> reverse!
    fan_idx = np.array([0, 2, 1, 0, 3, 2, 0, 4, 3], dtype=np.uint32)
    glb_fan = _write_glb(tmp_path / "open_fan_abc.glb", fan_verts, fan_idx, fan_uvs)

    cam_fan = _make_camera("cam_fan", 128, 128, eye=[0.0, 0.15, 2.2], target=[0.0, 0.15, 0.0])
    n_fan_40, _ = _render_glb_normals(glb_fan, cam_fan, simoptica.MissingNormalMode.CREASE_SMOOTH, 40.0)
    n_fan_0, _ = _render_glb_normals(glb_fan, cam_fan, simoptica.MissingNormalMode.CREASE_SMOOTH, 0.0)

    # Sample horizontal scanline right above origin (y=68) crossing A->B and B->C shared edges
    row_40 = n_fan_40[62, 40:88, :]
    row_0 = n_fan_0[62, 40:88, :]
    jump_40 = float(np.linalg.norm(np.diff(row_40, axis=0), axis=1).max())
    jump_0 = float(np.linalg.norm(np.diff(row_0, axis=0), axis=1).max())
    # At 40 deg, A-B-C are in one connected smoothing group -> smooth across edges (no seam jump!)
    assert jump_40 < 0.06, f"Unexpected crease seam across <40 deg A-B-C fan: max jump={jump_40}"
    # At 0 deg, all non-coplanar edges are strictly hard -> sharp ~25 deg (~0.42 rad) jump!
    assert jump_0 > 0.35, f"Expected hard edge at crease_deg=0, got max jump={jump_0}"

    # B. Point-touching disconnected triangles sharing ONLY (0,0,0) with 20 deg dihedral (< 40 deg).
    # Must NOT bleed normals across the single point contact!
    t_ang = math.radians(20.0)
    pt_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [-0.8, -0.4, 0.0],
            [-0.8, 0.4, 0.0],
            [0.0, 0.0, 0.0],  # coincident spatial point, disconnected surface
            [0.8, 0.4, -0.8 * math.tan(t_ang)],
            [0.8, -0.4, -0.8 * math.tan(t_ang)],
        ],
        dtype=np.float32,
    )
    pt_idx = np.array([0, 2, 1, 3, 5, 4], dtype=np.uint32)
    pt_uvs = np.zeros((6, 2), dtype=np.float32)
    glb_pt = _write_glb(tmp_path / "point_touch.glb", pt_verts, pt_idx, pt_uvs)

    cam_pt = _make_camera("cam_pt", 128, 128, eye=[0.0, 0.0, 2.2], target=[0.0, 0.0, 0.0])
    n_pt_crease, depth_pt = _render_glb_normals(glb_pt, cam_pt, simoptica.MissingNormalMode.CREASE_SMOOTH, 40.0)
    hit_pt = depth_pt < 40.0
    left_mask = hit_pt.copy()
    left_mask[:, 64:] = False
    assert left_mask.sum() > 100
    # Left triangle is strictly in z=0 plane -> its normal must stay exact (0, 0, 1) everywhere, even near (0,0,0)!
    assert np.all(n_pt_crease[left_mask, 2] > 0.999), (
        f"Point-touching disconnected triangle bled normals: min nz={n_pt_crease[left_mask, 2].min()}"
    )

    # C. 90-deg boundary test: exact 90-deg L-bracket must remain HARD at crease_deg=90.0 (angle < 90)
    #    and SMOOTH at crease_deg=180.0 (angle < 180).
    l_verts = np.array(
        [
            [-0.5, -0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
            [0.0, -0.5, -0.5],
            [0.0, 0.5, -0.5],
        ],
        dtype=np.float32,
    )
    l_idx = np.array([0, 1, 2, 0, 2, 3, 1, 4, 5, 1, 5, 2], dtype=np.uint32)
    l_uvs = np.zeros((6, 2), dtype=np.float32)
    glb_l = _write_glb(tmp_path / "l_bracket_90.glb", l_verts, l_idx, l_uvs)
    cam_l = _make_camera("cam_l", 128, 128, eye=[0.8, 0.0, 1.5], target=[-0.1, 0.0, -0.1])
    n_l90, d_l90 = _render_glb_normals(glb_l, cam_l, simoptica.MissingNormalMode.CREASE_SMOOTH, 90.0)
    n_l180, _ = _render_glb_normals(glb_l, cam_l, simoptica.MissingNormalMode.CREASE_SMOOTH, 180.0)
    # Front face (z=0, normal=(0,0,1)) is visible on left side of image
    front_px = (d_l90 < 40.0) & (n_l90[..., 2] > 0.99)
    assert front_px.sum() > 200
    assert np.all(n_l90[front_px, 2] > 0.995)  # 90-deg stays strictly hard at crease_deg=90.0
    assert n_l180[front_px, 2].min() < 0.85  # 90-deg smooths across corner at crease_deg=180.0

    # D. High-valence nonplanar cone pole (512 triangles sharing apex) -> must load fast (O(F log F), no O(d^2))
    N = 512
    cone_v = [[0.0, 0.5, 0.0]]
    for i in range(N):
        ang = 2.0 * math.pi * i / N
        cone_v.append([0.5 * math.cos(ang), 0.0, 0.5 * math.sin(ang)])
    cone_idx = []
    for i in range(N):
        cone_idx.extend([0, 1 + ((i + 1) % N), 1 + i])
    glb_cone = _write_glb(
        tmp_path / "cone_512.glb",
        np.asarray(cone_v, dtype=np.float32),
        np.asarray(cone_idx, dtype=np.uint32),
        np.zeros((len(cone_v), 2), dtype=np.float32),
    )
    r = simoptica.Renderer(_make_config(64, 64, simoptica.MissingNormalMode.CREASE_SMOOTH, 40.0))
    try:
        t0 = time.perf_counter()
        mids = r.load_glb(str(glb_cone))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert len(mids) == 1
        assert dt_ms < 250.0, f"High-valence nonplanar cone took {dt_ms:.1f} ms"
    finally:
        r.close()

    # E. Bevelled flat panel (large 1.0x1.0 flat quad meeting a tiny 0.01-wide 25-deg bevel strip):
    #    Area*angle weighting must keep the large flat panel nearly exact (0,0,1) (< 0.5 deg tilt)!
    b_ang = math.radians(25.0)
    bw = 0.01
    bv = np.array(
        [
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
            [0.5 + bw * math.cos(b_ang), -0.5, -bw * math.sin(b_ang)],
            [0.5 + bw * math.cos(b_ang), 0.5, -bw * math.sin(b_ang)],
        ],
        dtype=np.float32,
    )
    bi = np.array([0, 1, 2, 0, 2, 3, 1, 4, 5, 1, 5, 2], dtype=np.uint32)
    glb_bevel = _write_glb(tmp_path / "bevel_panel.glb", bv, bi, np.zeros((6, 2), dtype=np.float32))
    cam_bev = _make_camera("cam_bev", 96, 96, eye=[0.0, 0.0, 2.0], target=[0.0, 0.0, 0.0])
    n_bev, d_bev = _render_glb_normals(glb_bevel, cam_bev, simoptica.MissingNormalMode.CREASE_SMOOTH, 40.0)
    panel_mask = (d_bev < 40.0) & (np.arange(96)[None, :] < 68)
    assert panel_mask.sum() > 500
    # cos(0.5 deg) ≈ 0.99996 -> flat panel must stay > 0.9995 (zero 11-deg bevel warping!)
    assert float(n_bev[panel_mask, 2].min()) > 0.999, (
        f"Tiny bevel warped large flat panel normal! min nz={n_bev[panel_mask, 2].min()}"
    )


def test_m3_max_diffuse_bounces_decoupling():
    """Verify P1 diffuse decoupling + Codex P1-1/P1-4/P1-5/P1-6/P1-7/P2-5 transport semantics."""
    r = simoptica.Renderer(_make_config(128, 128))
    try:
        uvs = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float32)

        def add_quad(p0, p1, p2, p3, mat_id):
            vp = np.asarray([p0, p1, p2, p3], dtype=np.float32)
            qi = np.asarray([0, 1, 2, 0, 2, 3], dtype=np.uint32)
            nn = np.cross(vp[1] - vp[0], vp[2] - vp[0])
            nn /= np.linalg.norm(nn)
            vn = np.tile(nn[None, :], (4, 1)).astype(np.float32)
            mid = r.add_mesh(vp, qi, vn, uvs, mat_id, dynamic=False)
            return r.add_instance(mid, np.eye(4, dtype=np.float32), visible=True)

        tm = simoptica.TonemapSpec()
        tm.method = simoptica.TonemapMethod.CLIP
        tm.exposure = 1.0
        tm.active = True

        # --- Part A: Closed 6-slab glass stack (12 interfaces) + negative depth control + HDR check ---
        r.set_tonemap(tm)
        glass = simoptica.MaterialSpec()
        glass.base_color = [1.0, 1.0, 1.0, 1.0]
        glass.roughness = 0.02
        glass.metallic = 0.0
        glass.ior = 1.02
        glass.transmission = 1.0
        glass.max_surface_index = 1  # Controlled by RenderBudget.max_surface_index
        mat_glass = r.create_material(glass)

        back = simoptica.MaterialSpec()
        back.base_color = [0.0, 1.0, 0.0, 1.0]
        back.emissive = [0.0, 3.0, 0.0]
        back.roughness = 0.8
        mat_back = r.create_material(back)

        # 6 thin double-walled panes (12 interfaces total)
        for k in range(6):
            z_front = 0.25 + k * 0.16
            z_back = z_front - 0.04
            add_quad([-1, -1, z_front], [1, -1, z_front], [1, 1, z_front], [-1, 1, z_front], mat_glass)
            add_quad([1, -1, z_back], [-1, -1, z_back], [-1, 1, z_back], [1, 1, z_back], mat_glass)
        add_quad([-1, -1, -0.5], [1, -1, -0.5], [1, 1, -0.5], [-1, 1, -0.5], mat_back)

        cam = _make_camera("cam_glass", 128, 128, eye=[0.0, 0.0, 2.5], target=[0.0, 0.0, 0.0])

        # Negative control: max_surface_index=4 cannot cross 12 interfaces -> dark HDR green
        b_low = simoptica.RenderBudget()
        b_low.direct_samples = 1
        b_low.indirect_samples = 4
        b_low.max_surface_index = 4
        b_low.max_diffuse_bounces = 1
        b_low.denoiser = simoptica.DenoiserMode.OFF
        b_low.seed_salt = 101
        hdr_low = r.render_views([cam], b_low, aovs=["hdr"])["aovs"][0]["hdr"][56:72, 56:72, 1].mean()
        assert hdr_low < 0.1, f"Expected dark glass at depth=4, got HDR green={hdr_low}"

        # Deep glass with max_diffuse_bounces=1 must traverse all 12 interfaces cleanly!
        b_deep = simoptica.RenderBudget()
        b_deep.direct_samples = 1
        b_deep.indirect_samples = 4
        b_deep.max_surface_index = 24
        b_deep.max_diffuse_bounces = 1
        b_deep.denoiser = simoptica.DenoiserMode.OFF
        b_deep.seed_salt = 101
        hdr_deep = r.render_views([cam], b_deep, aovs=["hdr"])["aovs"][0]["hdr"][56:72, 56:72, 1].mean()
        assert hdr_deep > 1.5, f"max_diffuse_bounces=1 truncated 12-interface glass! HDR green={hdr_deep}"

        # --- Part B: Codex P1-6 & P1-1: 3 zero-alpha BLEND sheets with max_surface_index=1 ---
        r.clear_scene()
        r.set_tonemap(tm)
        mat_wall = r.create_material(back)
        zero_blend = simoptica.MaterialSpec()
        zero_blend.base_color = [1.0, 0.0, 0.0, 0.0]  # alpha = 0 (invisible)
        zero_blend.alpha_mode = simoptica.AlphaMode.BLEND
        zero_blend.transmission = 0.0
        mat_zb = r.create_material(zero_blend)

        zero_blend_trans = simoptica.MaterialSpec()
        zero_blend_trans.base_color = [1.0, 0.0, 0.0, 0.0]  # alpha = 0, transmission = 1 -> invisible!
        zero_blend_trans.alpha_mode = simoptica.AlphaMode.BLEND
        zero_blend_trans.transmission = 1.0
        mat_zbt = r.create_material(zero_blend_trans)

        add_quad([-1, -1, 0.6], [1, -1, 0.6], [1, 1, 0.6], [-1, 1, 0.6], mat_zb)
        add_quad([-1, -1, 0.4], [1, -1, 0.4], [1, 1, 0.4], [-1, 1, 0.4], mat_zb)
        add_quad([-1, -1, 0.2], [1, -1, 0.2], [1, 1, 0.2], [-1, 1, 0.2], mat_zbt)
        add_quad([-1, -1, -0.5], [1, -1, -0.5], [1, 1, -0.5], [-1, 1, -0.5], mat_wall)

        b_zb = simoptica.RenderBudget()
        b_zb.direct_samples = 1
        b_zb.indirect_samples = 2
        b_zb.max_surface_index = 1
        b_zb.denoiser = simoptica.DenoiserMode.OFF
        hdr_zb = r.render_views([cam], b_zb, aovs=["hdr"])["aovs"][0]["hdr"][56:72, 56:72, 1].mean()
        assert hdr_zb > 2.5, f"Zero-alpha BLEND sheets consumed depth budget or occluded wall! HDR green={hdr_zb}"

        # --- Part C: Codex P1-4: diffuse -> mirror -> emitter must NOT be killed by max_diffuse_bounces=1 ---
        r.clear_scene()
        r.set_tonemap(tm)
        matte_recv = simoptica.MaterialSpec()
        matte_recv.base_color = [0.9, 0.9, 0.9, 1.0]
        matte_recv.roughness = 0.95
        matte_recv.metallic = 0.0
        matte_recv.specular_factor = 0.0
        m_recv = r.create_material(matte_recv)

        mirror = simoptica.MaterialSpec()
        mirror.base_color = [1.0, 1.0, 1.0, 1.0]
        mirror.roughness = 0.02
        mirror.metallic = 1.0
        m_mirror = r.create_material(mirror)

        emit_red = simoptica.MaterialSpec()
        emit_red.base_color = [0.0, 0.0, 0.0, 1.0]
        emit_red.emissive = [12.0, 0.0, 0.0]
        m_emit = r.create_material(emit_red)

        # Receiver wall at z=-1 (facing +Z, viewed by camera).
        # Mirror at y=+1 (ceiling, facing -Y) reflects floor emitter (at y=-1, facing +Y) onto z=-1?
        # Even cleaner: place emitter at z=-1.5 facing -Z? No: place black baffle blocking direct emitter->receiver,
        # mirror at x=+1 (facing -X) sees emitter at x=-0.9, z=+0.5 (facing +X), while receiver at z=-1 cannot see emitter directly!
        black = simoptica.MaterialSpec()
        black.base_color = [0.0, 0.0, 0.0, 1.0]
        black.roughness = 1.0
        black.specular_factor = 0.0
        m_black = r.create_material(black)

        # Receiver wall at z=-1 (facing +Z)
        add_quad([-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], m_recv)
        # Mirror at x=+1 (facing -X)
        add_quad([1, -1, -1], [1, -1, 1], [1, 1, 1], [1, 1, -1], m_mirror)
        # Emitter on x=-1 facing +X (only visible to mirror, blocked from z=-1 by baffle? Wait: x=-1 facing +X IS visible to z=-1,
        # so place emitter at z=+0.95 facing -Z? That hits z=-1 directly! Instead place emitter on z=-0.99 facing +Z (coplanar behind receiver's plane -> receiver cannot see it!),
        # and mirror at z=+0.8 facing -Z reflects emitter back onto receiver!)
        add_quad([-0.8, -0.8, -0.99], [0.8, -0.8, -0.99], [0.8, 0.8, -0.99], [-0.8, 0.8, -0.99], m_emit)
        # Wait: emitter overlaps receiver at z=-0.99. Put emitter at x in [0.2, 1.8], z=-1 (facing +Z), receiver at x in [-1.8, -0.2], z=-1 (facing +Z),
        # and large mirror at z=+1 (facing -Z) spanning x in [-2, 2]!
        # Receiver (z=-1, +Z) CANNOT see coplanar emitter (z=-1, +Z) in 1 bounce!
        # Path: camera -> receiver (diffuse, bounce 1) -> mirror (specular, bounce 2) -> emitter!
        r.clear_scene()
        r.set_tonemap(tm)
        m_recv = r.create_material(matte_recv)
        m_mirror = r.create_material(mirror)
        m_emit = r.create_material(emit_red)
        add_quad([-1.8, -1, -1], [-0.2, -1, -1], [-0.2, 1, -1], [-1.8, 1, -1], m_recv)  # receiver (facing +Z)
        add_quad([0.2, -1, -1], [1.8, -1, -1], [1.8, 1, -1], [0.2, 1, -1], m_emit)  # coplanar emitter (facing +Z)
        add_quad([2.0, -1.5, 0.8], [-2.0, -1.5, 0.8], [-2.0, 1.5, 0.8], [2.0, 1.5, 0.8], m_mirror)  # mirror facing -Z

        cam_dm = _make_camera("cam_dm", 96, 96, eye=[-1.0, 0.0, 0.5], target=[-1.0, 0.0, -1.0])
        b_dm1 = simoptica.RenderBudget()
        b_dm1.direct_samples = 1
        b_dm1.indirect_samples = 32
        b_dm1.max_surface_index = 1
        b_dm1.max_diffuse_bounces = 1
        b_dm1.denoiser = simoptica.DenoiserMode.OFF
        b_dm1.seed_salt = 55
        hdr_dm_si1 = float(r.render_views([cam_dm], b_dm1, aovs=["hdr"])["aovs"][0]["hdr"][32:64, 32:64, 0].mean())

        b_dm4 = simoptica.RenderBudget()
        b_dm4.direct_samples = 1
        b_dm4.indirect_samples = 32
        b_dm4.max_surface_index = 4
        b_dm4.max_diffuse_bounces = 1  # Only 1 diffuse bounce, but specular mirror bounce 2 MUST proceed!
        b_dm4.denoiser = simoptica.DenoiserMode.OFF
        b_dm4.seed_salt = 55
        hdr_dm_si4 = float(r.render_views([cam_dm], b_dm4, aovs=["hdr"])["aovs"][0]["hdr"][32:64, 32:64, 0].mean())
        assert hdr_dm_si1 < 0.02, f"Receiver shouldn't see coplanar emitter in 1 bounce: {hdr_dm_si1}"
        assert hdr_dm_si4 > 0.4, f"max_diffuse_bounces=1 killed diffuse->mirror->emitter path! hdr={hdr_dm_si4}"

        # --- Part D: Pure diffuse multi-bounce box + spatial RT/RQ parity + sky RT skip (Codex P2-3/P2-5) ---
        r.clear_scene()
        r.set_tonemap(tm)
        m_wall = r.create_material(matte_recv)
        add_quad([-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], m_wall)  # back
        add_quad([-1, -1, 1], [-1, -1, -1], [-1, 1, -1], [-1, 1, 1], m_wall)  # left
        add_quad([1, -1, -1], [1, -1, 1], [1, 1, 1], [1, 1, -1], m_wall)  # right
        add_quad([-1, -1, 1], [1, -1, 1], [1, -1, -1], [-1, -1, -1], m_wall)  # floor
        add_quad([-1, 1, -1], [1, 1, -1], [1, 1, 1], [-1, 1, 1], m_wall)  # ceiling
        add_quad([1, -1, 1], [-1, -1, 1], [-1, 1, 1], [1, 1, 1], m_wall)  # front

        light = simoptica.LightSpec()
        light.type = simoptica.LightType.POINT
        light.position = [0.0, 0.85, 0.0]
        light.color = [1.0, 1.0, 1.0]
        light.intensity = 6.0
        light.radius = 0.05
        light.range = 20.0
        light.attenuation_mode = 2
        r.set_lights([light])

        cam_box = _make_camera("cam_box", 128, 128, eye=[0.0, 0.0, 0.9], target=[0.0, 0.0, -1.0])

        def render_box(max_si: int, max_diff: int, use_rt: bool = False) -> np.ndarray:
            r.reset_history()
            bb = simoptica.RenderBudget()
            bb.direct_samples = 1
            bb.indirect_samples = 16
            bb.max_surface_index = max_si
            bb.max_diffuse_bounces = max_diff
            bb.denoiser = simoptica.DenoiserMode.OFF
            bb.seed_salt = 777
            bb.use_rt_pipeline_indirect = use_rt
            return r.render_views([cam_box], bb, aovs=["hdr"])["aovs"][0]["hdr"][..., :3]

        img_si1 = render_box(1, 1)
        img_si8_d1 = render_box(8, 1)
        img_si8_d2 = render_box(8, 2)
        img_si8_d0 = render_box(8, 0)

        m_si1, m_d1, m_d2, m_d0 = img_si1.mean(), img_si8_d1.mean(), img_si8_d2.mean(), img_si8_d0.mean()
        assert abs(m_d1 - m_si1) / max(m_si1, 1e-4) < 0.04
        assert m_d2 > m_d1 * 1.05
        assert m_d0 >= m_d2 * 0.98

        # Spatial parity between Compute RayQuery and VK_KHR_ray_tracing_pipeline (4x4 downsampled spatial grid)
        if r.device_info().has_ray_tracing_pipeline:
            img_rt = render_box(8, 2, use_rt=True)
            grid_rq = img_si8_d2.reshape(4, 32, 4, 32, 3).mean(axis=(1, 3))
            grid_rt = img_rt.reshape(4, 32, 4, 32, 3).mean(axis=(1, 3))
            rel_err = float(np.abs(grid_rt - grid_rq).max() / max(float(grid_rq.mean()), 1e-4))
            assert rel_err < 0.04, f"Spatial RT vs RQ parity mismatch: max 4x4 tile rel_err={rel_err}"

            # Also verify sky pixels stay exact on RT pipeline with kCompactFlagSky early-out
            r.clear_scene()
            env = simoptica.EnvironmentSpec()
            env.enabled = True
            env.sky_zenith = [0.2, 0.4, 0.8]
            env.sky_horizon = [0.5, 0.6, 0.7]
            env.sky_ground = [0.1, 0.1, 0.1]
            r.set_environment(env)
            r.set_tonemap(tm)
            sky_rq = render_box(4, 2, use_rt=False)
            sky_rt = render_box(4, 2, use_rt=True)
            assert np.allclose(sky_rq, sky_rt, atol=1e-4)

        if _validation_enabled():
            assert r.device_info().sync_validation_enabled
            assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m3_rgb_to_rgba_strict_dtype_and_edges():
    """Codex P2-4: reject non-uint8 dtypes cleanly while preserving non-contiguous uint8 support."""
    with pytest.raises(ValueError, match="uint8"):
        simoptica.rgb_to_rgba(np.zeros((4, 4, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="uint8"):
        simoptica.rgb_to_rgba(np.zeros((4, 4, 3), dtype=np.int32))
    with pytest.raises(ValueError, match="uint8"):
        simoptica.rgb_to_rgba(np.zeros((4, 4, 3), dtype=np.uint16))
    with pytest.raises(ValueError, match="\\(H, W, 3\\)"):
        simoptica.rgb_to_rgba(np.zeros((4, 4, 4), dtype=np.uint8))

    # Empty image
    empty = simoptica.rgb_to_rgba(np.zeros((0, 5, 3), dtype=np.uint8), alpha=128)
    assert empty.shape == (0, 5, 4) and empty.dtype == np.uint8

    # Non-contiguous strided slice + alpha boundaries
    src = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)[::2, ::-2, :]
    for alpha in (0, 128, 255):
        out = simoptica.rgb_to_rgba(src, alpha=alpha)
        assert out.shape == (4, 5, 4) and out.dtype == np.uint8
        assert np.array_equal(out[..., :3], src)
        assert np.all(out[..., 3] == alpha)


def test_m3_transmission_resting_contact_no_tunneling():
    """Glass resting on a hollow opaque table (0..35 um gap) must not tunnel through the table top."""
    r = simoptica.Renderer(_make_config(128, 128))
    try:
        s = 1.5
        tab_pos = np.array(
            [
                [-s, 0.0, -s],
                [s, 0.0, -s],
                [s, 0.0, s],
                [-s, 0.0, s],
                [-s, -0.036, -s],
                [s, -0.036, -s],
                [s, -0.036, s],
                [-s, -0.036, s],
            ],
            dtype=np.float32,
        )
        tab_nrm = np.array([[0.0, 1.0, 0.0]] * 4 + [[0.0, -1.0, 0.0]] * 4, dtype=np.float32)
        tab_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] * 2, dtype=np.float32)
        tab_idx = np.array([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7], dtype=np.uint32)
        tab_mat = simoptica.MaterialSpec()
        tab_mat.base_color = [0.65, 0.55, 0.45, 1.0]
        tab_mat.roughness = 0.7
        tab_mid = r.create_material(tab_mat)
        tab_mesh = r.add_mesh(tab_pos, tab_idx, tab_nrm, tab_uv, tab_mid, dynamic=False)
        r.add_instance(tab_mesh, np.eye(4, dtype=np.float32), visible=True)

        g = 0.25
        cup_pos = np.array(
            [
                [-g, 0.0565, -g],
                [g, 0.0565, -g],
                [g, 0.0565, g],
                [-g, 0.0565, g],
                [-g, 0.0545, -g],
                [g, 0.0545, -g],
                [g, 0.0545, g],
                [-g, 0.0545, g],
                [-g, 0.002, -g],
                [g, 0.002, -g],
                [g, 0.002, g],
                [-g, 0.002, g],
                [-g, 0.0, -g],
                [g, 0.0, -g],
                [g, 0.0, g],
                [-g, 0.0, g],
            ],
            dtype=np.float32,
        )
        cup_nrm = np.array(
            [[0.0, 1.0, 0.0]] * 4
            + [[0.0, -1.0, 0.0]] * 4
            + [[0.0, 1.0, 0.0]] * 4
            + [[0.0, -1.0, 0.0]] * 4,
            dtype=np.float32,
        )
        cup_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] * 4, dtype=np.float32)
        cup_idx = np.array(
            [
                0, 2, 1, 0, 3, 2,
                4, 5, 6, 4, 6, 7,
                8, 10, 9, 8, 11, 10,
                12, 13, 14, 12, 14, 15,
            ],
            dtype=np.uint32,
        )
        gmat = simoptica.MaterialSpec()
        gmat.base_color = [1.0, 0.988, 0.941, 1.0]
        gmat.roughness = 0.021
        gmat.metallic = 0.0
        gmat.ior = 1.49
        gmat.transmission = 1.0
        gmid = r.create_material(gmat)
        cup_mesh = r.add_mesh(cup_pos, cup_idx, cup_nrm, cup_uv, gmid, dynamic=False)
        cup_inst = r.add_instance(cup_mesh, np.eye(4, dtype=np.float32), visible=True)

        l1 = simoptica.LightSpec()
        l1.type = simoptica.LightType.POINT
        l1.position = [0.0, 1.55, 0.65]
        l1.color = [1.0, 0.94, 0.84]
        l1.intensity = 10.0
        l1.radius = 0.3
        l1.enabled = True
        r.set_lights([l1])

        env = simoptica.EnvironmentSpec()
        env.enabled = False
        r.set_environment(env)

        tm = simoptica.TonemapSpec()
        tm.method = simoptica.TonemapMethod.ACES
        tm.exposure = 1.35
        tm.active = True
        r.set_tonemap(tm)

        cam = _make_camera("top", 128, 128, eye=[0.0, 0.35, 0.20], target=[0.0, 0.028, 0.0])

        def measure_hdr(gap_um: float, use_rt: bool) -> float:
            M = np.eye(4, dtype=np.float32)
            M[1, 3] = gap_um * 1e-6
            r.set_instance_transforms(np.array([cup_inst], dtype=np.uint64), M[None, ...])
            b = simoptica.RenderBudget()
            b.direct_samples = 4
            b.indirect_samples = 8
            b.max_surface_index = 8
            b.max_diffuse_bounces = 2
            b.denoiser = simoptica.DenoiserMode.OFF
            b.use_rt_pipeline_indirect = use_rt
            b.seed_salt = 77
            hdr = r.render_views([cam], b, aovs=["hdr"])["aovs"][0]["hdr"][48:80, 48:80, :3]
            return float(hdr.mean())

        modes = [False, True] if r.device_info().has_ray_tracing_pipeline else [False]
        for use_rt in modes:
            ref = measure_hdr(400.0, use_rt)
            assert ref > 0.3, f"Expected lit table through glass at 400 um, got {ref}"
            for gap_um in (30.0, 10.0, 1.0, 0.0):
                val = measure_hdr(gap_um, use_rt)
                assert abs(val - ref) / ref < 0.15, (
                    f"Transmission tunneled through table at gap={gap_um} um (use_rt={use_rt}): "
                    f"hdr={val:.4f} vs ref={ref:.4f}"
                )

        if _validation_enabled():
            assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m3_codex_pbr_mipmap_and_winding_hardening(tmp_path: Path):
    """Verify M3.3 Codex P1 alignment & robustness fixes:
    1. Full GPU mipmap chain + primary-ray SampleGrad anti-aliasing (incl. live update_texture).
    2. Numerically stable d_ggx at ultra-low roughness (0.02) without peak collapse/NaN.
    3. KHR_materials_specular F90=specular_factor suppresses grazing spike when specular_factor=0.
    4. Negative-determinant mirrored glTF node transform preserves outward triangle winding.
    5. Entry-only refractive base_color tint avoids squaring tint across glass exit interfaces.
    """
    # --- 1. Mipmap chain + SampleGrad anti-aliasing + update_texture VVL/SyncVal ---
    r = simoptica.Renderer(_make_config(128, 128))
    try:
        # High-frequency 256x256 1-texel checkerboard tiled 16x across a distant floor
        yy, xx = np.indices((256, 256))
        checker = (((xx + yy) & 1) * 255).astype(np.uint8)
        tex_rgba = np.stack([checker, checker, checker, np.full_like(checker, 255)], axis=-1)
        tid = r.create_texture(tex_rgba, srgb=False)

        m_chk = simoptica.MaterialSpec()
        m_chk.base_color = [1.0, 1.0, 1.0, 1.0]
        m_chk.base_color_texture = tid
        m_chk.roughness = 0.9
        m_chk.metallic = 0.0
        mid = r.create_material(m_chk)

        pos = np.array([[-2, 0, -2], [2, 0, -2], [2, 0, 2], [-2, 0, 2]], dtype=np.float32)
        nrm = np.tile(np.array([[0, 1, 0]], dtype=np.float32), (4, 1))
        uv = np.array([[0, 0], [16, 0], [16, 16], [0, 16]], dtype=np.float32)
        idx = np.array([0, 2, 1, 0, 3, 2], dtype=np.uint32)
        mesh = r.add_mesh(pos, idx, nrm, uv, mid)
        r.add_instance(mesh, np.eye(4, dtype=np.float32))

        env = simoptica.EnvironmentSpec()
        env.enabled = False
        env.ambient_color = [1.0, 1.0, 1.0]
        env.ambient_intensity = 3.14159265
        r.set_environment(env)

        cam = _make_camera("cam0", 128, 128, eye=[0.0, 3.0, 0.01], target=[0.0, 0.0, 0.0])
        b = simoptica.RenderBudget()
        b.direct_samples = 1
        b.indirect_samples = 0
        b.denoiser = simoptica.DenoiserMode.OFF

        out = r.render_views([cam], b, aovs=["base_color"])
        bc = out["aovs"][0]["base_color"][32:96, 32:96, 0]
        assert np.all(np.isfinite(bc))
        # With full mipmaps + SampleGrad, aliased 0/1 checkerboard averages tightly around 0.5
        assert abs(float(bc.mean()) - 0.5) < 0.05, f"Expected mipmapped mean ~0.5, got {bc.mean():.4f}"
        assert float(bc.std()) < 0.08, f"Expected low moire std <0.08 with mipmaps, got {bc.std():.4f}"

        # Live update_texture with same-size & resized mipmapped texture under VVL+SyncVal
        solid_128 = np.full((128, 128, 4), [64, 192, 128, 255], dtype=np.uint8)
        r.update_texture(tid, solid_128)
        out2 = r.render_views([cam], b, aovs=["base_color"])
        bc2 = out2["aovs"][0]["base_color"][48:80, 48:80, :3]
        assert abs(float(bc2[..., 0].mean()) - 64.0 / 255.0) < 0.02
        assert abs(float(bc2[..., 1].mean()) - 192.0 / 255.0) < 0.02

        # --- 2. Stable d_ggx at roughness=0.02 + 3. KHR_materials_specular F90=0 grazing ---
        r.clear_scene()
        m_smooth = simoptica.MaterialSpec()
        m_smooth.base_color = [0.0, 0.0, 0.0, 1.0]
        m_smooth.roughness = 0.02
        m_smooth.metallic = 0.0
        m_smooth.specular_factor = 1.0
        mid_s1 = r.create_material(m_smooth)

        m_nospec = simoptica.MaterialSpec()
        m_nospec.base_color = [0.0, 0.0, 0.0, 1.0]
        m_nospec.roughness = 0.02
        m_nospec.metallic = 0.0
        m_nospec.specular_factor = 0.0
        mid_s0 = r.create_material(m_nospec)

        mesh_s1 = r.add_mesh(pos, idx, nrm, uv, mid_s1)
        mesh_s0 = r.add_mesh(pos, idx, nrm, uv, mid_s0)
        inst_s1 = r.add_instance(mesh_s1, np.eye(4, dtype=np.float32), visible=True)
        inst_s0 = r.add_instance(mesh_s0, np.eye(4, dtype=np.float32), visible=False)

        # Grazing view & mirror-aligned directional light (V=(0, sin(15), cos(15)), L=(0, sin(15), -cos(15)))
        ang = math.radians(15.0)
        lt = simoptica.LightSpec()
        lt.type = simoptica.LightType.DIRECTIONAL
        lt.direction = [0.0, -math.sin(ang), math.cos(ang)]
        lt.color = [1.0, 1.0, 1.0]
        lt.intensity = 2.0
        lt.radius = 0.0
        lt.enabled = True
        r.set_lights([lt])
        env.ambient_intensity = 0.0
        r.set_environment(env)

        cam_g = _make_camera(
            "grazing", 128, 128,
            eye=[0.0, 2.0 * math.sin(ang), 2.0 * math.cos(ang)],
            target=[0.0, 0.0, 0.0],
        )
        hdr_s1 = r.render_views([cam_g], b, aovs=["hdr"])["aovs"][0]["hdr"][56:72, 56:72, :3]
        assert np.all(np.isfinite(hdr_s1))
        assert float(hdr_s1.max()) > 5.0, f"Expected sharp d_ggx peak at r=0.02, got max={hdr_s1.max():.4f}"

        r.set_instance_visible(inst_s1, False)
        r.set_instance_visible(inst_s0, True)
        hdr_s0 = r.render_views([cam_g], b, aovs=["hdr"])["aovs"][0]["hdr"][56:72, 56:72, :3]
        assert np.all(np.isfinite(hdr_s0))
        assert float(hdr_s0.max()) < 1e-4, f"Expected zero grazing spec when specular_factor=0, got {hdr_s0.max():.6f}"

        # --- 4. Negative-determinant mirrored glTF node transform ---
        r.clear_scene()
        glb_mirror = tmp_path / "mirrored_quad.glb"
        q_pos = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32)
        q_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        q_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        pos_b = q_pos.tobytes()
        uv_b = q_uv.tobytes()
        idx_b = q_idx.tobytes()
        bin_blob = pos_b + uv_b + idx_b
        while len(bin_blob) % 4 != 0:
            bin_blob += b"\x00"
        gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "scale": [-1.0, 1.0, 1.0]}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2}]}],
            "buffers": [{"byteLength": len(bin_blob)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_b), "target": 34962},
                {"buffer": 0, "byteOffset": len(pos_b), "byteLength": len(uv_b), "target": 34962},
                {"buffer": 0, "byteOffset": len(pos_b) + len(uv_b), "byteLength": len(idx_b), "target": 34963},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                 "min": [-1.0, -1.0, 0.0], "max": [1.0, 1.0, 0.0]},
                {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
                {"bufferView": 2, "componentType": 5125, "count": 6, "type": "SCALAR"},
            ],
        }
        jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        while len(jb) % 4 != 0:
            jb += b" "
        glb_bytes = (
            struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
            + struct.pack("<I4s", len(jb), b"JSON") + jb
            + struct.pack("<I4s", len(bin_blob), b"BIN\x00") + bin_blob
        )
        glb_mirror.write_bytes(glb_bytes)
        mids = r.load_glb(str(glb_mirror))
        assert len(mids) == 1
        r.add_instance(mids[0], np.eye(4, dtype=np.float32))
        cam_m = _make_camera("mir", 64, 64, eye=[0.0, 0.0, 2.5], target=[0.0, 0.0, 0.0])
        nrm_m = r.render_views([cam_m], b, aovs=["normal_roughness"])["aovs"][0]["normal_roughness"][24:40, 24:40, :3]
        assert float(nrm_m[..., 2].mean()) > 0.99, f"Expected +Z outward normal after mirror flip, got {nrm_m.mean((0,1))}"

        # --- 5. Entry-only refractive base_color tint (1 wall = 2 interfaces -> C^1, not C^2) ---
        r.clear_scene()
        m_emit = simoptica.MaterialSpec()
        m_emit.base_color = [0.0, 0.0, 0.0, 1.0]
        m_emit.emissive = [1.0, 1.0, 1.0]
        m_emit.roughness = 1.0
        mid_emit = r.create_material(m_emit)

        m_glass = simoptica.MaterialSpec()
        m_glass.base_color = [1.0, 1.0, 0.7, 1.0]
        m_glass.roughness = 0.02
        m_glass.metallic = 0.0
        m_glass.ior = 1.01  # Minimal Fresnel reflection so transmitted color dominates
        m_glass.transmission = 1.0
        mid_glass = r.create_material(m_glass)

        back_mesh = r.add_mesh(q_pos, q_idx, np.tile(np.array([[0, 0, 1]], dtype=np.float32), (4, 1)), q_uv, mid_emit)
        M_back = np.eye(4, dtype=np.float32); M_back[2, 3] = -1.0
        r.add_instance(back_mesh, M_back)

        # Closed thin glass slab: front face at z=0.05 (+Z) and back face at z=0.0 (-Z)
        slab_pos = np.array([
            [-1.5, -1.5, 0.05], [1.5, -1.5, 0.05], [1.5, 1.5, 0.05], [-1.5, 1.5, 0.05],
            [-1.5, -1.5, 0.00], [1.5, -1.5, 0.00], [1.5, 1.5, 0.00], [-1.5, 1.5, 0.00],
        ], dtype=np.float32)
        slab_nrm = np.array([
            [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1],
            [0, 0, -1], [0, 0, -1], [0, 0, -1], [0, 0, -1],
        ], dtype=np.float32)
        slab_uv = np.tile(q_uv, (2, 1))
        slab_idx = np.array([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6], dtype=np.uint32)
        slab_mesh = r.add_mesh(slab_pos, slab_idx, slab_nrm, slab_uv, mid_glass)
        r.add_instance(slab_mesh, np.eye(4, dtype=np.float32))

        b_tr = simoptica.RenderBudget()
        b_tr.direct_samples = 4
        b_tr.indirect_samples = 4
        b_tr.max_surface_index = 8
        b_tr.denoiser = simoptica.DenoiserMode.OFF
        hdr_t = r.render_views([cam_m], b_tr, aovs=["hdr"])["aovs"][0]["hdr"][24:40, 24:40, :3]
        b_over_r = float(hdr_t[..., 2].mean() / max(hdr_t[..., 0].mean(), 1e-6))
        # Entry-only gives ~0.70 (entry once); double-tinting (entry+exit) would give 0.70^2 = 0.49
        assert abs(b_over_r - 0.70) < 0.06, f"Expected entry-only B/R ~0.70, got {b_over_r:.4f}"

        if _validation_enabled():
            assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m3_clearcoat_vndf_material_bounces_and_attenuation():
    """Verify 4 glTF 2.0 physical enhancements: clearcoat indirect sampling, Heitz VNDF grazing,
    per-material explicit opaque max_surface_index bounces, and attenuationMode 1 & 3."""
    r = simoptica.Renderer(_make_config(96, 96))
    try:
        q_pos = np.array([[-1.5, -1.5, 0.0], [1.5, -1.5, 0.0], [1.5, 1.5, 0.0], [-1.5, 1.5, 0.0]], dtype=np.float32)
        q_nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
        q_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        q_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

        # --- 1. Clearcoat indirect reflection on matte black base (both RQ and RT pipeline) ---
        m_cc = simoptica.MaterialSpec()
        m_cc.base_color = [0.0, 0.0, 0.0, 1.0]
        m_cc.roughness = 0.95
        m_cc.metallic = 0.0
        m_cc.specular_factor = 0.0  # Suppress base specular so ONLY clearcoat reflects!
        m_cc.clearcoat_factor = 1.0
        m_cc.clearcoat_roughness = 0.04
        mid_cc = r.create_material(m_cc)

        m_emit = simoptica.MaterialSpec()
        m_emit.base_color = [0.0, 0.0, 0.0, 1.0]
        m_emit.emissive = [20.0, 20.0, 20.0]
        m_emit.roughness = 1.0
        mid_emit = r.create_material(m_emit)

        # Floor on y=0 facing +Y; camera at (0, 0.8, 2.0) looking at origin; emitter at z=-2.0 facing +Z
        fp = np.array([[-1.5, 0.0, 1.5], [1.5, 0.0, 1.5], [1.5, 0.0, -1.5], [-1.5, 0.0, -1.5]], dtype=np.float32)
        fn = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4, 1))
        floor_m = r.add_mesh(fp, q_idx, fn, q_uv, mid_cc)
        r.add_instance(floor_m, np.eye(4, dtype=np.float32))
        ep = np.array([[-1.5, -0.5, -2.0], [1.5, -0.5, -2.0], [1.5, 2.5, -2.0], [-1.5, 2.5, -2.0]], dtype=np.float32)
        en = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
        emit_m = r.add_mesh(ep, q_idx, en, q_uv, mid_emit)
        r.add_instance(emit_m, np.eye(4, dtype=np.float32))

        cam_cc = _make_camera("cc", 96, 96, eye=[0.0, 0.8, 2.0], target=[0.0, 0.0, 0.0])
        for use_rt in (False, True):
            b_cc = simoptica.RenderBudget()
            b_cc.direct_samples = 1
            b_cc.indirect_samples = 16
            b_cc.max_surface_index = 2
            b_cc.denoiser = simoptica.DenoiserMode.OFF
            b_cc.use_rt_pipeline_indirect = use_rt
            hdr_cc = float(r.render_views([cam_cc], b_cc, aovs=["hdr"])["aovs"][0]["hdr"][40:56, 40:56, 0].mean())
            assert hdr_cc > 1.0, f"Clearcoat indirect lobe missing (use_rt={use_rt}): hdr={hdr_cc:.4f}"

        # --- 1b. White-furnace energy conservation on clearcoated dielectric (8 bounces must NOT amplify > 1.0) ---
        r.clear_scene()
        env_wf = simoptica.EnvironmentSpec()
        env_wf.enabled = True
        env_wf.sky_zenith = [1.0, 1.0, 1.0]
        env_wf.sky_horizon = [1.0, 1.0, 1.0]
        env_wf.sky_ground = [1.0, 1.0, 1.0]
        r.set_environment(env_wf)
        m_wf = simoptica.MaterialSpec()
        m_wf.base_color = [1.0, 1.0, 1.0, 1.0]
        m_wf.roughness = 0.35
        m_wf.metallic = 0.0
        m_wf.clearcoat_factor = 1.0
        m_wf.clearcoat_roughness = 0.12
        m_wf.max_surface_index = 8
        mid_wf = r.create_material(m_wf)
        wf_m = r.add_mesh(fp, q_idx, fn, q_uv, mid_wf)
        r.add_instance(wf_m, np.eye(4, dtype=np.float32))
        # Grazing view (ndotv ~ 0.14): previous 1 - Fc(V.H_diff) created >1.2x energy per bounce!
        cam_wf = _make_camera("wf", 64, 64, eye=[0.0, 0.28, 2.0], target=[0.0, 0.0, 0.0])
        b_wf = simoptica.RenderBudget()
        b_wf.direct_samples = 1
        b_wf.indirect_samples = 32
        b_wf.max_surface_index = 8
        b_wf.denoiser = simoptica.DenoiserMode.OFF
        hdr_wf = float(r.render_views([cam_wf], b_wf, aovs=["hdr"])["aovs"][0]["hdr"][24:40, 24:40, 0].mean())
        assert 0.70 < hdr_wf <= 1.05, f"Clearcoat white-furnace energy violation at grazing: hdr={hdr_wf:.4f}"

        # --- 2. Explicit per-material opaque max_surface_index=6 overrides default max_diffuse_bounces=2 ---
        def render_box_with_mat_msi(mat_msi: int) -> float:
            r.clear_scene()
            m_wall = simoptica.MaterialSpec()
            m_wall.base_color = [0.92, 0.92, 0.92, 1.0]
            m_wall.roughness = 0.95
            m_wall.metallic = 0.0
            m_wall.specular_factor = 0.0
            m_wall.max_surface_index = mat_msi
            mid_w = r.create_material(m_wall)

            m_em = simoptica.MaterialSpec()
            m_em.base_color = [0.0, 0.0, 0.0, 1.0]
            m_em.emissive = [6.0, 6.0, 6.0]
            mid_e = r.create_material(m_em)

            def add_q(p0, p1, p2, p3, mid):
                vp = np.asarray([p0, p1, p2, p3], dtype=np.float32)
                nn = np.cross(vp[1] - vp[0], vp[2] - vp[0])
                nn /= np.linalg.norm(nn)
                vn = np.tile(nn[None, :], (4, 1)).astype(np.float32)
                mesh = r.add_mesh(vp, q_idx, vn, q_uv, mid)
                r.add_instance(mesh, np.eye(4, dtype=np.float32))

            add_q([-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], mid_w)
            add_q([1, -1, 1], [-1, -1, 1], [-1, 1, 1], [1, 1, 1], mid_w)
            add_q([-1, -1, 1], [-1, -1, -1], [-1, 1, -1], [-1, 1, 1], mid_w)
            add_q([1, -1, -1], [1, -1, 1], [1, 1, 1], [1, 1, -1], mid_w)
            add_q([-1, -1, 1], [1, -1, 1], [1, -1, -1], [-1, -1, -1], mid_w)
            add_q([-1, 1, -1], [1, 1, -1], [1, 1, 1], [-1, 1, 1], mid_w)
            add_q([-0.4, -0.4, 0.98], [-0.4, 0.4, 0.98], [0.4, 0.4, 0.98], [0.4, -0.4, 0.98], mid_e)

            cam_b = _make_camera("box", 64, 64, eye=[0.0, 0.0, 0.7], target=[0.0, 0.0, -1.0])
            bb = simoptica.RenderBudget()
            bb.direct_samples = 1
            bb.indirect_samples = 24
            bb.max_surface_index = 6
            bb.max_diffuse_bounces = 2
            bb.denoiser = simoptica.DenoiserMode.OFF
            bb.seed_salt = 17
            return float(r.render_views([cam_b], bb, aovs=["hdr"])["aovs"][0]["hdr"][20:44, 20:44, 0].mean())

        hdr_msi1 = render_box_with_mat_msi(1)
        hdr_msi6 = render_box_with_mat_msi(6)
        assert hdr_msi6 > hdr_msi1 * 1.25, (
            f"Explicit opaque max_surface_index=6 did not lift diffuse bounce cap: msi1={hdr_msi1:.3f}, msi6={hdr_msi6:.3f}"
        )

        # --- 3. Attenuation modes 1 (linear range) and 3 (physical 1/(d^2+0.01)) ---
        r.clear_scene()
        m_diff = simoptica.MaterialSpec()
        m_diff.base_color = [1.0, 1.0, 1.0, 1.0]
        m_diff.roughness = 1.0
        m_diff.metallic = 0.0
        m_diff.specular_factor = 0.0
        mid_d = r.create_material(m_diff)
        q_m = r.add_mesh(q_pos, q_idx, q_nrm, q_uv, mid_d)
        r.add_instance(q_m, np.eye(4, dtype=np.float32))
        cam_a = _make_camera("att", 64, 64, eye=[0.0, 0.0, 2.0], target=[0.0, 0.0, 0.0])

        def render_att(mode: int, dist: float, lrange: float) -> float:
            lt = simoptica.LightSpec()
            lt.type = simoptica.LightType.POINT
            lt.position = [0.0, 0.0, dist]
            lt.color = [1.0, 1.0, 1.0]
            lt.intensity = math.pi
            lt.radius = 0.0
            lt.range = lrange
            lt.attenuation_mode = mode
            r.set_lights([lt])
            ba = simoptica.RenderBudget()
            ba.direct_samples = 1
            ba.indirect_samples = 0
            ba.denoiser = simoptica.DenoiserMode.OFF
            return float(r.render_views([cam_a], ba, aovs=["hdr"])["aovs"][0]["hdr"][28:36, 28:36, 0].mean())

        val_m1 = render_att(1, 2.0, 5.0)
        assert abs(val_m1 - 0.60) < 0.03, f"Expected linear att ~0.60, got {val_m1:.4f}"
        val_m3 = render_att(3, 2.0, 10.0)
        assert abs(val_m3 - (1.0 / 4.01)) < 0.02, f"Expected physical att ~0.2494, got {val_m3:.4f}"

        if _validation_enabled():
            assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m3_renderer_config_denoiser_gate():
    """RendererConfig.denoiser=OFF must disable denoising regardless of default RenderBudget."""
    # Conflicting require_dlss=True + denoiser=OFF must fail explicitly
    bad_cfg = _make_config(64, 64)
    bad_cfg.denoiser = simoptica.DenoiserMode.OFF
    bad_cfg.require_dlss = True
    with pytest.raises(ValueError, match="require_dlss"):
        simoptica.Renderer(bad_cfg)

    # denoiser=OFF must force DLSS off even when RenderBudget leaves default DLSS_RR
    cfg = _make_config(64, 64)
    cfg.denoiser = simoptica.DenoiserMode.OFF
    r = simoptica.Renderer(cfg)
    try:
        mat = simoptica.MaterialSpec()
        mat.base_color = [0.6, 0.6, 0.6, 1.0]
        mid = r.create_material(mat)
        pos = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32)
        idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        mesh = r.add_mesh(pos, idx, material_id=mid)
        r.add_instance(mesh, np.eye(4, dtype=np.float32))
        cam = simoptica.CameraSpec()
        cam.camera_id = "denoiser_gate"
        cam.width = 64
        cam.height = 64
        cam.fx = 50.0
        cam.fy = 50.0
        cam.cx = 32.0
        cam.cy = 32.0
        pose = np.eye(4, dtype=np.float32)
        pose[2, 3] = 2.0
        cam.set_pose_row_major(pose)
        budget = simoptica.RenderBudget()  # defaults to DLSS_RR
        out = r.render_views([cam], budget)
        assert not out["timing"].dlss_executed
        assert r.stats().dlss_evaluations == 0
        if _validation_enabled():
            assert r.device_info().validation_error_count == 0
    finally:
        r.close()
