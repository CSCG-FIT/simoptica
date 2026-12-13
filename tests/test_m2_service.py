# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0

"""M2 tests for pure-Python simoptica_service protocol: version, lease fencing,
request_id idempotency, SHM ACK/cleanup, timeout drain, crash auto-restart, and real GPU E2E."""

from __future__ import annotations

from multiprocessing import shared_memory
import os
import sys

import numpy as np
import pytest

_PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from simoptica_service import (  # noqa: E402
    PROTOCOL_VERSION,
    LeaseMismatchError,
    ProtocolVersionError,
    ServiceTimeoutError,
    SimOpticaServiceClient,
)
from simoptica_service.protocol import raise_for_error as _raise_for_error  # noqa: E402


def _sample_views():
    return [
        {"camera_id": "cam0", "width": 64, "height": 48},
        {"camera_id": "cam1", "width": 64, "height": 48},
    ]


def test_m2_service_protocol_lease_idempotency_and_shm_cleanup():
    with SimOpticaServiceClient(backend="mock", shm_slots=2) as client:
        # 1. Protocol version mismatch must be rejected
        bad_ver = client.raw_request("ping", {}, protocol_version=PROTOCOL_VERSION + 99)
        with pytest.raises(ProtocolVersionError):
            _raise_for_error(bad_ver)

        # 2. Lease fencing: wrong/stale lease must be rejected
        bad_lease = client.raw_request("stats", {}, lease="stale-lease-xyz")
        with pytest.raises(LeaseMismatchError):
            _raise_for_error(bad_lease)

        # 3. Unauthenticated acquire_lease rejected, and single-session lease blocks non-forced second acquire
        unauth_lease = client.raw_request("acquire_lease", {"force": True}, lease=None, include_auth=False)
        assert not unauth_lease["ok"] and unauth_lease["error_code"] == "UNAUTHORIZED"
        dup_lease = client.raw_request("acquire_lease", {"force": False}, lease=None, include_auth=True)
        with pytest.raises(LeaseMismatchError):
            _raise_for_error(dup_lease)

        # 4. Zero-copy SHM render + explicit ACK + request_id idempotency across slot overwrite (Codex M2 P1-3)
        req_id = "idempotent-req-001"
        r1 = client.render_views(_sample_views(), aovs=["base_color", "depth"], request_id=req_id)
        assert not r1["idempotent_replay"]
        assert len(r1["rgb"]) == 2
        assert r1["rgb"][0].shape == (48, 64, 3)
        assert "base_color" in r1["aovs"][0] and "depth" in r1["aovs"][0]
        assert r1["aovs"][0]["depth"].shape == (48, 64)
        stats_after_1 = client.stats()["output_frames"]
        assert stats_after_1 == 2

        # Interpose new renders that overwrite all SHM slots, then replay req_id -> MUST return r1's exact pixels!
        r_other1 = client.render_views(_sample_views(), request_id="overwrite-slot-1")
        r_other2 = client.render_views(_sample_views(), request_id="overwrite-slot-2")
        assert not np.array_equal(r_other1["rgb"][0], r1["rgb"][0])
        assert not np.array_equal(r_other2["rgb"][0], r1["rgb"][0])
        stats_before_replay = client.stats()["output_frames"]

        r2 = client.render_views(_sample_views(), aovs=["base_color", "depth"], request_id=req_id)
        assert r2["idempotent_replay"]
        assert r2["timeline_value"] == r1["timeline_value"]
        assert np.array_equal(r2["rgb"][0], r1["rgb"][0])
        assert np.array_equal(r2["rgb"][1], r1["rgb"][1])
        assert np.array_equal(r2["aovs"][0]["depth"], r1["aovs"][0]["depth"])
        assert client.stats()["output_frames"] == stats_before_replay

        # Reusing same request_id with different payload must fail with REQUEST_ID_CONFLICT
        conflict = client.raw_request(
            "render_views_shm",
            {"views": [{"camera_id": "diff", "width": 32, "height": 32}], "budget": {}, "aovs": []},
            request_id=req_id,
        )
        assert not conflict["ok"] and conflict["error_code"] == "REQUEST_ID_CONFLICT"

        # Unauthorized shutdown with wrong lease & no auth token must be rejected (Codex M2 P1-8)
        bad_shut = client.raw_request("shutdown", {}, lease="wrong-lease", include_auth=False)
        assert not bad_shut["ok"] and bad_shut["error_code"] == "LEASE_MISMATCH"

        # SHM slots must all be ACKed (in_use == 0)
        ping_info = client.ping()
        assert ping_info["shm_in_use"] == 0
        shm_names = list(ping_info["shm_names"])
        assert len(shm_names) >= 1

    # After clean close, worker must have unlinked all SHM segments (zero leak)
    for name in shm_names:
        with pytest.raises(FileNotFoundError):
            shm = shared_memory.SharedMemory(name=name, create=False)
            shm.close()


def test_m2_service_timeout_drain_and_crash_auto_restart():
    reconnect_events: list[int] = []

    def _on_reconnect(cli: SimOpticaServiceClient) -> None:
        reconnect_events.append(cli.worker_pid)

    with SimOpticaServiceClient(
        backend="mock", shm_slots=1, auto_restart=True, on_reconnect=_on_reconnect
    ) as client:
        orig_pid = client.worker_pid

        # 1. Timeout drain: slow render exceeds timeout_ms -> server cancels & releases SHM slot
        client.set_mock_delay(0.35)
        with pytest.raises(ServiceTimeoutError):
            client.render_views(_sample_views(), timeout_ms=40)

        # SHM slot must have been released on timeout and pending_cancelled incremented
        assert client.ping()["shm_in_use"] == 0
        assert client.stats()["pending_cancelled"] >= 1

        # Next normal render succeeds cleanly
        client.set_mock_delay(0.0)
        ok_res = client.render_views(_sample_views())
        assert ok_res["rgb"][0].mean() > 0

        # 2. Worker crash -> client auto-restarts worker, invokes on_reconnect, and succeeds!
        try:
            client.raw_request("simulate_crash", {})
        except Exception:
            pass

        recovered = client.render_views(_sample_views())
        assert recovered["rgb"][0].shape == (48, 64, 3)
        assert client.restart_count == 1
        assert client.worker_pid != orig_pid
        assert len(reconnect_events) == 1
        assert reconnect_events[0] == client.worker_pid

    # 3. Crash WITHOUT on_reconnect must NOT silently render an empty scene (Codex M2 P1-7)
    from simoptica_service import WorkerCrashedError

    with SimOpticaServiceClient(backend="mock", shm_slots=1, auto_restart=True, on_reconnect=None) as cli2:
        try:
            cli2.raw_request("simulate_crash", {})
        except Exception:
            pass
        with pytest.raises(WorkerCrashedError, match="on_reconnect"):
            cli2.render_views(_sample_views())
        assert cli2.restart_count == 1


def test_m2_service_real_gpu_end_to_end():
    """End-to-end real GPU simoptica.Renderer inside resident simoptica_service worker via SHM."""
    cfg = {
        "width": 128,
        "height": 96,
        "denoiser": "OFF",
        "enable_validation": os.environ.get("SIMOPTICA_VALIDATION", "0") not in ("", "0")
        or os.environ.get("VIBOT_VALIDATION", "0") not in ("", "0"),
        "enable_cuda_interop": False,
    }
    with SimOpticaServiceClient(backend="simoptica", renderer_config=cfg, shm_slots=2) as client:
        di = client.device_info()
        assert di["device_name"]

        mat_id = client.create_material({"base_color": [0.2, 0.75, 0.35, 1.0], "roughness": 0.4})
        pos = np.array([[-1.2, -1.2, 0], [1.2, -1.2, 0], [1.2, 1.2, 0], [-1.2, 1.2, 0]], dtype=np.float32)
        idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        nrm = np.array([[0, 0, 1]] * 4, dtype=np.float32)
        uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float32)
        mesh_id = client.add_mesh(pos, idx, nrm, uv, mat_id)
        client.add_instance(mesh_id, np.eye(4, dtype=np.float32))
        client.set_lights(
            [{"type": "POINT", "position": [0.2, 0.4, 2.2], "intensity": 20.0, "color": [1.0, 1.0, 1.0]}]
        )

        pose = np.eye(4, dtype=np.float32)
        pose[2, 3] = 2.5
        views = [
            {
                "camera_id": "svc_cam0",
                "width": 128,
                "height": 96,
                "fx": 120.0,
                "fy": 120.0,
                "cx": 64.0,
                "cy": 48.0,
                "pose_row_major": pose.tolist(),
            }
        ]
        budget = {"direct_samples": 1, "indirect_samples": 2, "denoiser": "OFF"}
        with client.render_views_shm(views, budget, aovs=["base_color", "depth"]) as (frames, meta):
            assert len(frames) == 1
            assert frames[0].shape == (96, 128, 3)
            # Green quad lit by point light -> G channel clearly dominates
            center = frames[0][48, 64]
            assert int(center[1]) > int(center[0]) + 25
            assert meta["timeline_value"] >= 1
            # Service AOV transport verified over SHM (Codex M2 P1-6)
            assert "base_color" in meta["aovs"][0] and "depth" in meta["aovs"][0]
            assert np.allclose(meta["aovs"][0]["base_color"][48, 64, :3], [0.2, 0.75, 0.35], atol=0.03)
            assert abs(float(meta["aovs"][0]["depth"][48, 64]) - 2.5) < 0.05

        # Negative timeout_ms must fail preflight WITHOUT stranding pending ticket (Codex M2 P1-5)
        bad_to = client.raw_request(
            "render_views_shm",
            {"views": views, "budget": budget, "aovs": [], "timeout_ms": -1},
        )
        assert not bad_to["ok"]
        # Subsequent render succeeds cleanly!
        ok_after = client.render_views(views, budget)
        assert ok_after["rgb"][0].shape == (96, 128, 3)

        # simulate_crash must be forbidden on production simoptica backend (Codex M2 P1-8)
        crash_resp = client.raw_request("simulate_crash", {})
        assert not crash_resp["ok"]

        assert client.ping()["shm_in_use"] == 0
        if cfg["enable_validation"]:
            di2 = client.device_info()
            assert di2["sync_validation_enabled"]
            assert di2["validation_error_count"] == 0


def test_m2_service_partial_frame_timeout_distinguished_from_idle():
    """Partial header/payload timeouts must raise PartialFrameTimeoutError (not silent idle continue)."""
    import socket as _sock
    import struct as _struct
    from simoptica_service.protocol import PartialFrameTimeoutError, recv_frame

    # 1. Clean idle timeout (0 bytes received) -> raw socket.timeout
    s1, s2 = _sock.socketpair()
    try:
        s1.settimeout(0.05)
        with pytest.raises(_sock.timeout):
            recv_frame(s1)
    finally:
        s1.close()
        s2.close()

    # 2. Partial header (2 of 4 bytes) -> PartialFrameTimeoutError
    s1, s2 = _sock.socketpair()
    try:
        s1.settimeout(0.05)
        s2.sendall(b"\x00\x00")
        with pytest.raises(PartialFrameTimeoutError):
            recv_frame(s1)
    finally:
        s1.close()
        s2.close()

    # 3. Partial payload (header says 10 bytes, only 3 arrive) -> PartialFrameTimeoutError
    s1, s2 = _sock.socketpair()
    try:
        s1.settimeout(0.05)
        s2.sendall(_struct.pack("!I", 10) + b"{} ")
        with pytest.raises(PartialFrameTimeoutError):
            recv_frame(s1)
    finally:
        s1.close()
        s2.close()
