# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0
"""Minimal synthetic PBR + AOV quickstart for SimOptica.

Renders a studio scene containing matte, metallic, clearcoat, and refractive
glass spheres under a soft spherical area light, saving RGB and G-buffer AOVs.

Usage:
    PYTHONPATH=_bin/Release python examples/quickstart.py --out quickstart_out
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = REPO_ROOT / "_bin" / "Release"
if BIN_DIR.exists() and str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

import simoptica  # noqa: E402


def make_uv_sphere(radius: float = 0.25, rings: int = 36, sectors: int = 48):
    """Build a smooth-normal UV sphere centered at the origin."""
    verts = []
    norms = []
    uvs = []
    for r in range(rings + 1):
        v = r / rings
        theta = v * math.pi
        sin_t, cos_t = math.sin(theta), math.cos(theta)
        for s in range(sectors + 1):
            u = s / sectors
            phi = u * 2.0 * math.pi
            nx = sin_t * math.cos(phi)
            ny = cos_t
            nz = sin_t * math.sin(phi)
            verts.append((radius * nx, radius * ny, radius * nz))
            norms.append((nx, ny, nz))
            uvs.append((u, v))
    indices = []
    stride = sectors + 1
    for r in range(rings):
        for s in range(sectors):
            a = r * stride + s
            b = a + stride
            indices.extend((a, a + 1, b, a + 1, b + 1, b))
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(indices, dtype=np.uint32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
    )


def make_lookat_pose(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Build a 4x4 row-major world_from_camera matrix (camera looks along -Z, +Y up)."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    mat = np.eye(4, dtype=np.float32)
    mat[:3, 0] = right
    mat[:3, 1] = true_up
    mat[:3, 2] = -fwd
    mat[:3, 3] = eye
    return mat


def make_checker_texture(size: int = 512, tiles: int = 12) -> np.ndarray:
    """Create a warm architectural studio tile texture (sRGB uint8)."""
    y, x = np.mgrid[0:size, 0:size]
    cell = ((x * tiles // size) + (y * tiles // size)) % 2
    light = np.array([216, 210, 200], dtype=np.uint8)
    dark = np.array([154, 148, 138], dtype=np.uint8)
    img = np.where(cell[..., None] == 0, light, dark)
    return np.ascontiguousarray(img, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="SimOptica synthetic PBR + AOV quickstart")
    parser.add_argument("--out", type=Path, default=Path("quickstart_out"))
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--save-aov-strip", type=Path, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = simoptica.RendererConfig()
    cfg.width = args.width
    cfg.height = args.height
    cfg.denoiser = simoptica.DenoiserMode.DLSS_RR if simoptica.BUILD_ENABLE_DLSS else simoptica.DenoiserMode.OFF

    renderer = simoptica.Renderer(cfg)
    try:
        # 1. Studio floor & backdrop with procedural tile texture
        floor_tex = renderer.create_texture(make_checker_texture(), srgb=True)
        floor_mat = simoptica.MaterialSpec()
        floor_mat.base_color = [1.0, 1.0, 1.0, 1.0]
        floor_mat.base_color_texture = floor_tex
        floor_mat.roughness = 0.55
        floor_mid = renderer.create_material(floor_mat)

        f_pos = np.array([[-3.5, 0.0, -3.5], [3.5, 0.0, -3.5], [3.5, 0.0, 3.5], [-3.5, 0.0, 3.5]], dtype=np.float32)
        f_idx = np.array([0, 2, 1, 0, 3, 2], dtype=np.uint32)
        f_nrm = np.array([[0.0, 1.0, 0.0]] * 4, dtype=np.float32)
        f_uv = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]], dtype=np.float32)
        floor_mesh = renderer.add_mesh(f_pos, f_idx, normals=f_nrm, uvs=f_uv, material_id=floor_mid)
        renderer.add_instance(floor_mesh, np.eye(4, dtype=np.float32))

        wall_mat = simoptica.MaterialSpec()
        wall_mat.base_color = [0.22, 0.25, 0.30, 1.0]
        wall_mat.roughness = 0.85
        wall_mid = renderer.create_material(wall_mat)
        w_pos = np.array([[-3.5, 0.0, -1.4], [3.5, 0.0, -1.4], [3.5, 2.8, -1.4], [-3.5, 2.8, -1.4]], dtype=np.float32)
        w_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        w_nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
        wall_mesh = renderer.add_mesh(w_pos, w_idx, normals=w_nrm, material_id=wall_mid)
        renderer.add_instance(wall_mesh, np.eye(4, dtype=np.float32))

        # 2. Four PBR material spheres: Matte Ceramic, Brushed Gold, Clearcoat Red, Tinted Glass
        sp_pos, sp_idx, sp_nrm, sp_uv = make_uv_sphere(radius=0.28)
        specs = [
            (-0.96, [0.18, 0.52, 0.78, 1.0], 0.75, 0.0, 0.0, 0.0, 0.0, 1.5, [1.0, 1.0, 1.0], 1e6, 2),
            (-0.32, [0.95, 0.76, 0.36, 1.0], 0.16, 1.0, 0.0, 0.0, 0.0, 1.5, [1.0, 1.0, 1.0], 1e6, 2),
            (0.32, [0.76, 0.10, 0.12, 1.0], 0.42, 0.0, 1.0, 0.08, 0.0, 1.5, [1.0, 1.0, 1.0], 1e6, 2),
            (0.96, [0.98, 0.99, 1.00, 1.0], 0.03, 0.0, 0.0, 0.0, 0.96, 1.50, [0.55, 0.90, 0.85], 0.45, 16),
        ]
        for x, bc, rough, metal, cc, cc_r, trans, ior, att_col, att_d, max_b in specs:
            ms = simoptica.MaterialSpec()
            ms.base_color = bc
            ms.roughness = rough
            ms.metallic = metal
            ms.clearcoat_factor = cc
            ms.clearcoat_roughness = cc_r
            ms.transmission = trans
            ms.ior = ior
            ms.attenuation_color = att_col
            ms.attenuation_distance = att_d
            ms.max_surface_index = max_b
            mid = renderer.create_material(ms)
            mesh = renderer.add_mesh(sp_pos, sp_idx, normals=sp_nrm, uvs=sp_uv, material_id=mid)
            pose = np.eye(4, dtype=np.float32)
            pose[0, 3] = x
            pose[1, 3] = 0.28
            renderer.add_instance(mesh, pose)

        # 3. Soft studio key + cool fill lights & Khronos PBR Neutral tonemapping
        key = simoptica.LightSpec()
        key.type = simoptica.LightType.POINT
        key.position = [-1.4, 2.2, 1.6]
        key.color = [1.0, 0.96, 0.90]
        key.intensity = 28.0
        key.radius = 0.65
        key.attenuation_mode = 2

        fill = simoptica.LightSpec()
        fill.type = simoptica.LightType.POINT
        fill.position = [1.9, 1.5, 1.8]
        fill.color = [0.75, 0.86, 1.0]
        fill.intensity = 10.0
        fill.radius = 0.80
        fill.attenuation_mode = 2
        renderer.set_lights([key, fill])

        env = simoptica.EnvironmentSpec()
        env.enabled = True
        env.ambient_color = [0.65, 0.72, 0.82]
        env.ambient_intensity = 0.18
        env.sky_zenith = [0.35, 0.45, 0.62]
        env.sky_horizon = [0.72, 0.76, 0.80]
        env.sky_ground = [0.16, 0.16, 0.18]
        renderer.set_environment(env)

        tm = simoptica.TonemapSpec()
        tm.method = simoptica.TonemapMethod.KHRONOS_PBR_NEUTRAL
        tm.exposure = 1.1
        tm.active = True
        renderer.set_tonemap(tm)

        # 4. Camera & render (with AOVs)
        cam = simoptica.CameraSpec()
        cam.camera_id = "studio"
        cam.width = args.width
        cam.height = args.height
        cam.fx = args.width * 0.92
        cam.fy = args.width * 0.92
        cam.cx = args.width * 0.5
        cam.cy = args.height * 0.5
        cam.set_pose_row_major(make_lookat_pose([0.0, 0.95, 2.45], [0.0, 0.28, 0.0]))

        budget = simoptica.RenderBudget()
        budget.direct_samples = 1
        budget.indirect_samples = args.spp
        budget.max_surface_index = 16
        budget.max_diffuse_bounces = 2
        budget.denoiser = cfg.denoiser

        aovs = ["base_color", "normal_roughness", "irradiance", "depth"]
        # Warm up 4 frames if DLSS-RR is active
        warmup = 4 if cfg.denoiser == simoptica.DenoiserMode.DLSS_RR else 1
        for _ in range(warmup):
            res = renderer.render_views([cam], budget, aovs=aovs)

        rgb = res["rgb"][0]
        aov0 = res["aovs"][0]
        Image.fromarray(rgb).save(args.out / "quickstart_rgb.png")
        print(f"Saved {args.out / 'quickstart_rgb.png'} ({rgb.shape}, {res['timing'].total_ms:.2f} ms)")

        if args.save_aov_strip is not None:
            bc = np.clip(aov0["base_color"][..., :3], 0.0, 1.0)
            bc_u8 = (np.power(bc, 1.0 / 2.2) * 255.0).astype(np.uint8)
            nrm = np.clip(aov0["normal_roughness"][..., :3] * 0.5 + 0.5, 0.0, 1.0)
            nrm_u8 = (nrm * 255.0).astype(np.uint8)
            irr = aov0["irradiance"][..., :3]
            irr_tm = irr / (1.0 + irr)
            irr_u8 = (np.power(np.clip(irr_tm, 0.0, 1.0), 1.0 / 2.2) * 255.0).astype(np.uint8)

            panels = [rgb, bc_u8, nrm_u8, irr_u8]
            labels = ["Path-Traced RGB (DLSS-RR)", "AOV: base_color", "AOV: normal_roughness", "AOV: irradiance"]
            pw, ph = 480, 270
            bar = 30
            gap = 6
            canvas = Image.new("RGB", (pw * 2 + gap * 3, (ph + bar) * 2 + gap * 3), (20, 22, 26))
            from PIL import ImageDraw

            draw = ImageDraw.Draw(canvas)
            for idx_p, (arr, lbl) in enumerate(zip(panels, labels)):
                r_i, c_i = divmod(idx_p, 2)
                x0 = gap + c_i * (pw + gap)
                y0 = gap + r_i * (ph + bar + gap)
                draw.rectangle([x0, y0, x0 + pw - 1, y0 + bar - 1], fill=(32, 36, 44))
                draw.text((x0 + 10, y0 + 8), lbl, fill=(235, 238, 245))
                im = Image.fromarray(arr).resize((pw, ph), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0 + bar))
            args.save_aov_strip.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(args.save_aov_strip, quality=92, optimize=True)
            print(f"Saved AOV showcase: {args.save_aov_strip}")
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
