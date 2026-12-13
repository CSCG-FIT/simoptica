# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0
"""M0 verification probes covering all Spec 2/3/4 and Codex M0 hardening requirements."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = Path(os.environ.get("SIMOPTICA_BIN_DIR", str(REPO_ROOT / "_bin" / "Release")))
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

import simoptica  # noqa: E402

REQUIRE_VALIDATION = os.environ.get("SIMOPTICA_VALIDATION", "0") not in ("", "0") or os.environ.get(
    "VIBOT_VALIDATION", "0"
) not in ("", "0")


def _make_views(width: int = 1280, height: int = 720, names=("top", "left", "right")):
    views = []
    for name in names:
        cam = simoptica.CameraSpec()
        cam.camera_id = name
        cam.width = width
        cam.height = height
        cam.fx = 900.0
        cam.fy = 900.0
        cam.cx = width * 0.5
        cam.cy = height * 0.5
        views.append(cam)
    return views


def _make_config(*, require_dlss: bool = False, enable_cuda: bool = True, cuda_device: int = -1, cache_dir: str = ""):
    cfg = simoptica.RendererConfig()
    cfg.cuda_device = cuda_device
    # Default shader_dir left empty to test relocatable packaged shaders resolution
    cfg.denoiser = simoptica.DenoiserMode.DLSS_RR if simoptica.BUILD_ENABLE_DLSS else simoptica.DenoiserMode.OFF
    cfg.require_dlss = require_dlss
    cfg.enable_cuda_interop = enable_cuda and simoptica.BUILD_ENABLE_CUDA_INTEROP
    cfg.enable_validation = REQUIRE_VALIDATION
    cfg.pipeline_cache_dir = cache_dir
    return cfg


def _expected_passthrough_rgb(width: int, height: int, view_index: int, frame_index: int) -> np.ndarray:
    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    uv_x = (xx + 0.5) / float(width)
    uv_y = (yy + 0.5) / float(height)
    checker = (((xx.astype(np.uint32) >> 5) ^ (yy.astype(np.uint32) >> 5)) & 1) != 0
    tint = 0.15 * float(view_index)
    wave = 0.05 * np.sin(float(frame_index) * 0.25 + uv_x * 6.2831853)

    r = np.where(checker, 0.55 + tint, 0.22)
    g = np.where(checker, 0.35, 0.45 + tint)
    b = np.where(checker, 0.25, 0.62)
    albedo = np.clip(np.stack([r, g, b], axis=-1), 0.05, 0.95)
    hdr = albedo * (0.85 + 0.35 * uv_y[..., None] + wave[..., None])
    # Quantize through float16 like RGBA16F storage image
    hdr = hdr.astype(np.float16).astype(np.float32)
    c = np.clip(hdr, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(np.floor(srgb * 255.0 + 0.5), 0.0, 255.0).astype(np.uint8)


def test_m0_device_info_features_and_negative_contracts():
    with tempfile.TemporaryDirectory() as tmpdir:
        r = simoptica.Renderer(_make_config(cache_dir=tmpdir))
        try:
            info = r.device_info()
            assert info.device_name
            assert info.has_ray_query is True
            assert info.validation_error_count == 0
            if REQUIRE_VALIDATION:
                assert info.validation_enabled is True
            if simoptica.BUILD_ENABLE_DLSS:
                assert info.has_dlss_rr is True
            if simoptica.BUILD_ENABLE_CUDA_INTEROP:
                assert info.has_cuda_interop is True
        finally:
            r.close()

    # Negative: require_dlss=True on OFF builds must fail loudly
    if not simoptica.BUILD_ENABLE_DLSS:
        with pytest.raises(RuntimeError, match="DLSS-RR"):
            simoptica.Renderer(_make_config(require_dlss=True))

    # Negative: explicit invalid CUDA device index must fail (never silently fall back)
    with pytest.raises(RuntimeError, match="cuda_device"):
        simoptica.Renderer(_make_config(cuda_device=99))


def test_m0_passthrough_reference_exact_packing():
    """Verify aligned 4-pixel->3xuint32 RGB8 packing matches independent CPU formula."""
    r = simoptica.Renderer(_make_config())
    try:
        budget = simoptica.RenderBudget()
        budget.denoiser = simoptica.DenoiserMode.OFF
        for width, height in [(68, 36), (640, 480)]:
            views = _make_views(width, height, ("top", "left"))
            out = r.run_m0_probe(views, budget, frame_index=3)
            for k in range(2):
                ref = _expected_passthrough_rgb(width, height, k, 3)
                max_abs = int(np.max(np.abs(out["rgb"][k].astype(np.int32) - ref.astype(np.int32))))
                assert max_abs <= 1, f"{width}x{height} view {k} packing diff max_abs={max_abs}"
        assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m0_multi_session_interleaved_and_canonical_runtime():
    """Interleaved sessions, explicit vs auto GPU identity, and subprocess exit hygiene."""
    views = _make_views(640, 480, ("top", "left"))
    budget = simoptica.RenderBudget()
    budget.denoiser = simoptica.DenoiserMode.DLSS_RR if simoptica.BUILD_ENABLE_DLSS else simoptica.DenoiserMode.OFF

    r1 = simoptica.Renderer(_make_config(cuda_device=-1))
    out1 = r1.run_m0_probe(views, budget, frame_index=0)
    assert out1["rgb"][0].shape == (480, 640, 3)

    # Second session with explicit cuda_device=0 (when CUDA enabled) shares same canonical GPU UUID
    r2 = simoptica.Renderer(_make_config(cuda_device=0 if simoptica.BUILD_ENABLE_CUDA_INTEROP else -1))
    assert r1.device_info().gpu_uuid_hex == r2.device_info().gpu_uuid_hex
    out2 = r2.run_m0_probe(views, budget, frame_index=1)
    assert out2["rgb"][0].shape == (480, 640, 3)

    r1.close()
    assert r1.is_closed is True
    out2b = r2.run_m0_probe(views, budget, frame_index=2)
    assert out2b["rgb"][0].shape == (480, 640, 3)
    assert r2.device_info().validation_error_count == 0
    r2.close()

    # Subprocess teardown check: clean exit code 0 with real probe execution
    code = (
        f"import sys; sys.path.insert(0, {str(BIN_DIR)!r}); import simoptica; "
        "cfg = simoptica.RendererConfig(); "
        "cfg.denoiser = simoptica.DenoiserMode.DLSS_RR if simoptica.BUILD_ENABLE_DLSS else simoptica.DenoiserMode.OFF; "
        "r = simoptica.Renderer(cfg); "
        "c = simoptica.CameraSpec(); c.width = 320; c.height = 240; "
        "b = simoptica.RenderBudget(); b.denoiser = cfg.denoiser; "
        "r.run_m0_probe([c], b, 0); "
        "assert r.device_info().validation_error_count == 0"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Subprocess exit failed: {proc.returncode}\n{proc.stderr}"


def test_m0_three_camera_dlss_rr_and_cpu_timing_breakdown():
    """Verify real 3-camera 1280x720 NGX DLSS-RR evaluation and capture CPU timing breakdown."""
    r = simoptica.Renderer(_make_config(require_dlss=bool(simoptica.BUILD_ENABLE_DLSS)))
    try:
        views = _make_views(1280, 720, ("top", "left", "right"))
        budget = simoptica.RenderBudget()
        budget.direct_samples = 1
        budget.indirect_samples = 4
        budget.denoiser = simoptica.DenoiserMode.DLSS_RR if simoptica.BUILD_ENABLE_DLSS else simoptica.DenoiserMode.OFF

        for i in range(4):
            r.run_m0_probe(views, budget, frame_index=i)
        r.reset_stats()

        timings = []
        last_out = None
        for i in range(20):
            out = r.run_m0_probe(views, budget, frame_index=4 + i)
            timings.append(out["timing"])
            last_out = out

        stats = r.stats()
        assert stats.output_frames == 20 * 3
        assert stats.path_samples == 20 * 3 * 4
        assert stats.history_commits == 20 * 3
        if simoptica.BUILD_ENABLE_DLSS:
            assert stats.dlss_evaluations == 20 * 3
            assert all(t.dlss_executed for t in timings)
        else:
            assert stats.dlss_evaluations == 0

        for k in range(3):
            img = last_out["rgb"][k]
            assert img.shape == (720, 1280, 3)
            assert img.dtype == np.uint8
            assert img.std() > 5.0
        assert not np.array_equal(last_out["rgb"][0], last_out["rgb"][1])
        assert not np.array_equal(last_out["rgb"][1], last_out["rgb"][2])

        summary = {
            "device_name": r.device_info().device_name,
            "gpu_uuid": r.device_info().gpu_uuid_hex,
            "dlss_executed": bool(timings[-1].dlss_executed),
            "validation_enabled": r.device_info().validation_enabled,
            "validation_error_count": r.device_info().validation_error_count,
            "samples": len(timings),
            "median_ms": {
                "prepare_ms": round(statistics.median(t.prepare_ms for t in timings), 4),
                "record_pre_ngx_ms": round(statistics.median(t.record_pre_ngx_ms for t in timings), 4),
                "ngx_evaluate_cpu_ms": round(statistics.median(t.ngx_evaluate_cpu_ms for t in timings), 4),
                "record_post_ngx_ms": round(statistics.median(t.record_post_ngx_ms for t in timings), 4),
                "queue_submit_ms": round(statistics.median(t.queue_submit_ms for t in timings), 4),
                "gpu_wait_ms": round(statistics.median(t.gpu_wait_ms for t in timings), 4),
                "readback_copy_ms": round(statistics.median(t.readback_copy_ms for t in timings), 4),
                "total_ms": round(statistics.median(t.total_ms for t in timings), 4),
            },
        }
        print("\nM0_TIMING_SUMMARY=" + json.dumps(summary))

        out_json = os.environ.get("SIMOPTICA_M0_TIMING_JSON", "")
        if out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

        assert r.device_info().validation_error_count == 0
    finally:
        r.close()


def test_m0_cuda_dlpack_zero_copy_lifetime_and_stream_safety():
    """Verify zero-copy pointer identity, non-default stream sync, and survival across overwrite/resize/close."""
    if not simoptica.BUILD_ENABLE_CUDA_INTEROP:
        pytest.skip("Built with ENABLE_CUDA_INTEROP=OFF")
    import torch

    assert torch.cuda.is_available(), "CUDA-enabled build requires CUDA PyTorch in GPU acceptance."

    r = simoptica.Renderer(_make_config(enable_cuda=True))
    retained_tensors = []
    expected_arrays = []
    try:
        views = _make_views(1280, 720, ("top", "left", "right"))
        budget = simoptica.RenderBudget()
        budget.denoiser = simoptica.DenoiserMode.DLSS_RR if simoptica.BUILD_ENABLE_DLSS else simoptica.DenoiserMode.OFF

        out_f0 = r.run_m0_probe(views, budget, frame_index=7)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            for k in range(3):
                handle = r.export_cuda_view(k, s.cuda_stream)
                tensor = torch.from_dlpack(handle)
                # Prove true zero-copy pointer identity
                assert tensor.data_ptr() == handle.device_ptr
                assert tensor.is_cuda and tuple(tensor.shape) == (720, 1280, 3) and tensor.dtype == torch.uint8
                retained_tensors.append(tensor)
                expected_arrays.append(out_f0["rgb"][k].copy())

        # Overwrite with a new frame AND resize while previous PyTorch tensors are still retained!
        # Copy-on-write buffer rotation must prevent mutating retained_tensors.
        r.run_m0_probe(views, budget, frame_index=42)
        r.run_m0_probe(_make_views(640, 480, ("top",)), budget, frame_index=43)
        assert r.device_info().validation_error_count == 0
    finally:
        # Close renderer BEFORE reading back retained DLPack tensors (proves lifetime safety!)
        r.close()

    torch.cuda.synchronize()
    for k in range(3):
        got = retained_tensors[k].cpu().numpy()
        max_abs = int(np.max(np.abs(got.astype(np.int32) - expected_arrays[k].astype(np.int32))))
        assert max_abs == 0, f"retained DLPack view {k} corrupted after overwrite/resize/close: max_abs={max_abs}"
    retained_tensors.clear()


def test_m0_camera_isolation_spec_key_and_preflight_atomicity():
    """Verify per-camera resize & CameraSpecKey isolation plus duplicate/invalid preflight atomicity."""
    r = simoptica.Renderer(_make_config())
    try:
        budget = simoptica.RenderBudget()
        budget.denoiser = simoptica.DenoiserMode.DLSS_RR if simoptica.BUILD_ENABLE_DLSS else simoptica.DenoiserMode.OFF

        # Establish 3 independent camera histories (2 frames each)
        views = _make_views(640, 480, ("top", "left", "right"))
        r.run_m0_probe(views, budget, frame_index=0)
        r.run_m0_probe(views, budget, frame_index=1)
        assert r.camera_history_frames("top") == 2
        assert r.camera_history_frames("left") == 2
        assert r.camera_history_frames("right") == 2

        # Resize ONLY "left" -> "top" and "right" histories remain intact (2 frames)
        r.run_m0_probe(_make_views(1280, 720, ("left",)), budget, frame_index=2)
        assert r.camera_history_frames("left") == 1
        assert r.camera_history_frames("top") == 2
        assert r.camera_history_frames("right") == 2

        # Change fx on "right" (same resolution) -> CameraSpecKey resets ONLY "right"
        mod_views = _make_views(640, 480, ("top", "right"))
        mod_views[1].fx = 950.0
        r.run_m0_probe(mod_views, budget, frame_index=3)
        assert r.camera_history_frames("top") == 3
        assert r.camera_history_frames("right") == 1

        # Preflight failures must raise ValueError and leave stats/history completely untouched
        stats_before = r.stats()
        dup = _make_views(640, 480, ("top", "top"))
        with pytest.raises(ValueError, match="duplicate"):
            r.run_m0_probe(dup, budget, frame_index=4)

        bad_w = _make_views(640, 480, ("top",))
        bad_w[0].width = 0
        with pytest.raises(ValueError):
            r.run_m0_probe(bad_w, budget, frame_index=5)

        stats_after = r.stats()
        assert stats_after.output_frames == stats_before.output_frames
        assert stats_after.history_commits == stats_before.history_commits
        assert r.camera_history_frames("top") == 3
        assert r.device_info().validation_error_count == 0
    finally:
        r.close()
