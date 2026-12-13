# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python client for resident simoptica_service with SHM ACK, AOVs, auth, and safe auto-restart."""

from __future__ import annotations

import base64
from collections import deque
from contextlib import contextmanager
import json
from multiprocessing import shared_memory
import os
import queue
import secrets
import socket
import subprocess
import sys
import threading
from typing import Any, Callable, Iterator
import uuid

import numpy as np

from .protocol import (
    PROTOCOL_VERSION,
    ProtocolVersionError,
    ServiceError,
    ServiceTimeoutError,
    WorkerCrashedError,
    raise_for_error,
    recv_frame,
    send_frame,
)

_SCENE_DEPENDENT_OPS = frozenset(
    {
        "render_views_shm",
        "update_texture",
        "set_instance_transforms",
        "set_instance_visible",
        "update_mesh_vertices",
        "update_mesh_geometry",
    }
)


def _encode_ndarray(arr: np.ndarray) -> dict[str, Any]:
    c_arr = np.ascontiguousarray(arr)
    return {
        "dtype": str(c_arr.dtype),
        "shape": [int(x) for x in c_arr.shape],
        "data_b64": base64.b64encode(c_arr.tobytes()).decode("ascii"),
    }


class SimOpticaServiceClient:
    """Thread-safe client supervising a resident simoptica_service worker process."""

    def __init__(
        self,
        backend: str = "simoptica",
        renderer_config: dict[str, Any] | None = None,
        *,
        shm_slots: int = 2,
        ack_timeout_s: float = 30.0,
        rpc_timeout_s: float = 30.0,
        startup_timeout_s: float = 20.0,
        auto_restart: bool = True,
        on_reconnect: Callable[[SimOpticaServiceClient], None] | None = None,
        python_executable: str | None = None,
        extra_env: dict[str, str] | None = None,
        endpoint: dict[str, Any] | None = None,
    ) -> None:
        """Start a supervised ``simoptica_service.worker`` or connect to an external endpoint.

        Args:
            backend: ``"simoptica"`` (real GPU Vulkan renderer) or ``"mock"`` (CPU test worker).
            renderer_config: Optional dict forwarded to ``simoptica.RendererConfig``.
            shm_slots: Number of shared-memory transport slots managed by the worker.
            ack_timeout_s: Worker lease/ACK reclamation timeout for unreleased SHM slots.
            rpc_timeout_s: Default socket RPC timeout in seconds.
            startup_timeout_s: Startup handshake deadline for supervised workers.
            auto_restart: Restart crashed supervised workers automatically.
            on_reconnect: Callback ``fn(client)`` invoked after a supervised worker restart
                to restore scene state. Without ``on_reconnect``, post-restart render calls
                raise ``WorkerCrashedError`` instead of silently rendering an empty scene.
            python_executable: Python interpreter used to spawn the supervised worker.
            extra_env: Extra environment variables passed to the supervised worker.
            endpoint: Optional ``{"host", "port", "auth_token"}`` dict to attach to an
                already-running worker (disables ``auto_restart``).
        """
        self._backend = backend
        self._renderer_config = dict(renderer_config or {})
        self._shm_slots = int(shm_slots)
        self._ack_timeout_s = float(ack_timeout_s)
        self._rpc_timeout_s = float(rpc_timeout_s)
        self._startup_timeout_s = float(startup_timeout_s)
        self._external_endpoint = endpoint is not None
        self._auto_restart = False if self._external_endpoint else bool(auto_restart)
        self._on_reconnect = on_reconnect
        self._python_exe = python_executable or sys.executable
        self._extra_env = dict(extra_env or {})

        self._lock = threading.RLock()
        self._auth_token = (
            str(endpoint["auth_token"])
            if endpoint is not None
            else secrets.token_hex(32)
        )
        self._stderr_tail: deque[str] = deque(maxlen=64)
        self._proc: subprocess.Popen[str] | None = None
        self._sock: socket.socket | None = None
        self._host = str(endpoint["host"]) if endpoint is not None else "127.0.0.1"
        self._port = int(endpoint["port"]) if endpoint is not None else 0
        self._worker_pid = int(endpoint.get("pid", 0)) if endpoint is not None else 0
        self._lease: str | None = None
        self._restart_count = 0
        self._needs_scene_restore = False
        self._closed = False

        if self._external_endpoint:
            self._connect_external()
        else:
            self._start_worker_and_connect()

    def _connect_external(self) -> None:
        self._connect_socket()
        resp = self.raw_request("acquire_lease", {"force": True}, lease=None, include_auth=True)
        raise_for_error(resp)
        self._lease = str(resp["session_lease"])

    @property
    def session_lease(self) -> str | None:
        return self._lease

    @property
    def worker_pid(self) -> int:
        return self._worker_pid

    @property
    def restart_count(self) -> int:
        return self._restart_count

    @property
    def port(self) -> int:
        return self._port

    def _start_stderr_drain(self, stream: Any) -> None:
        def _reader() -> None:
            try:
                for line in stream:
                    self._stderr_tail.append(line.rstrip("\r\n"))
            except Exception:
                pass

        t = threading.Thread(target=_reader, daemon=True)
        t.start()

    def _connect_socket(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        sock = socket.create_connection((self._host, self._port), timeout=self._rpc_timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self._rpc_timeout_s)
        self._sock = sock

    def _start_worker_and_connect(self) -> None:
        self._stderr_tail.clear()
        env = os.environ.copy()
        env.update(self._extra_env)
        env["SIMOPTICA_SERVICE_AUTH_TOKEN"] = self._auth_token
        pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        prev_pp = env.get("PYTHONPATH", "")
        if pkg_root not in prev_pp.split(os.pathsep):
            env["PYTHONPATH"] = pkg_root + (os.pathsep + prev_pp if prev_pp else "")

        cmd = [
            self._python_exe,
            "-u",
            "-m",
            "simoptica_service.worker",
            "--backend",
            self._backend,
            "--config-json",
            json.dumps(self._renderer_config),
            "--shm-slots",
            str(self._shm_slots),
            "--ack-timeout-s",
            str(self._ack_timeout_s),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            assert self._proc.stdout is not None and self._proc.stderr is not None
            # Continuously drain stderr so worker logs can never fill pipe (Codex M2 P1-7)
            self._start_stderr_drain(self._proc.stderr)

            # Bounded startup wait for READY announcement (Codex M2 P1-7)
            ready_q: queue.Queue[str] = queue.Queue(maxsize=1)

            def _read_ready() -> None:
                try:
                    assert self._proc is not None and self._proc.stdout is not None
                    ready_q.put(self._proc.stdout.readline())
                except Exception:
                    ready_q.put("")

            threading.Thread(target=_read_ready, daemon=True).start()
            try:
                ready_line = ready_q.get(timeout=self._startup_timeout_s)
            except queue.Empty as exc:
                raise ServiceTimeoutError(
                    "STARTUP_TIMEOUT",
                    f"Worker did not announce READY within {self._startup_timeout_s}s; stderr={list(self._stderr_tail)}",
                ) from exc

            if not ready_line.startswith("READY "):
                raise RuntimeError(
                    f"Worker failed to start (stdout={ready_line!r}): {'; '.join(self._stderr_tail)}"
                )

            info = json.loads(ready_line[len("READY ") :])
            self._host = str(info["host"])
            self._port = int(info["port"])
            self._worker_pid = int(info["pid"])

            self._connect_socket()
            resp = self.raw_request("acquire_lease", {"force": True}, lease=None, include_auth=True)
            raise_for_error(resp)
            self._lease = str(resp["session_lease"])
        except BaseException:
            # Guarantee child process cleanup on ANY startup failure (Codex M2 P1-7)
            self._kill_proc()
            raise

    def _kill_proc(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=3.0)
            except Exception:
                pass
            self._proc = None

    def _restart_worker(self) -> None:
        self._kill_proc()
        self._lease = None
        self._start_worker_and_connect()
        self._restart_count += 1
        self._needs_scene_restore = True
        if self._on_reconnect is not None:
            # Allow on_reconnect() to restore scene assets/state before clearing the guard.
            self._needs_scene_restore = False
            try:
                self._on_reconnect(self)
            except Exception:
                self._needs_scene_restore = True
                raise

    def raw_request(
        self,
        op: str,
        payload: dict[str, Any] | None = None,
        *,
        request_id: str | None = None,
        protocol_version: int = PROTOCOL_VERSION,
        lease: str | None = "__DEFAULT__",
        timeout_s: float | None = None,
        include_auth: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise WorkerCrashedError("CLOSED", "Client is closed.")
            if self._sock is None:
                if not self._external_endpoint and (self._proc is None or self._proc.poll() is not None):
                    raise WorkerCrashedError("WORKER_CRASHED", "Worker process is not running.")
                try:
                    self._connect_socket()
                except OSError as exc:
                    raise WorkerCrashedError("WORKER_CRASHED", f"Worker reconnect failed: {exc}") from exc
            assert self._sock is not None

            actual_lease = self._lease if lease == "__DEFAULT__" else lease
            rid = request_id or uuid.uuid4().hex
            frame: dict[str, Any] = {
                "protocol_version": protocol_version,
                "session_lease": actual_lease,
                "request_id": rid,
                "op": op,
                "payload": payload or {},
            }
            if include_auth:
                frame["auth_token"] = self._auth_token

            prev_timeout = self._sock.gettimeout()
            if timeout_s is not None:
                self._sock.settimeout(float(timeout_s))
            try:
                send_frame(self._sock, frame)
                resp = recv_frame(self._sock)
            except socket.timeout as exc:
                # Close desynchronized TCP socket immediately on timeout (Codex M2 P1-4)
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
                raise ServiceTimeoutError("TIMEOUT", f"RPC {op!r} timed out: {exc}") from exc
            except (EOFError, ConnectionResetError, BrokenPipeError, OSError) as exc:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
                raise WorkerCrashedError("WORKER_CRASHED", f"Worker lost during {op!r}: {exc}") from exc
            finally:
                if self._sock is not None:
                    try:
                        self._sock.settimeout(prev_timeout)
                    except Exception:
                        pass

            # Correlate request_id & validate protocol_version on every response (Codex M2 P1-4)
            if resp.get("protocol_version") != PROTOCOL_VERSION:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
                raise ProtocolVersionError(
                    "PROTOCOL_VERSION_MISMATCH",
                    f"Worker returned unexpected protocol_version={resp.get('protocol_version')!r}",
                )
            if resp.get("request_id") != rid:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
                raise ServiceError(
                    "CORRELATION_MISMATCH",
                    f"Expected response request_id={rid!r}, got {resp.get('request_id')!r}",
                )
            return resp

    def _call(
        self,
        op: str,
        payload: dict[str, Any] | None = None,
        *,
        request_id: str | None = None,
        timeout_s: float | None = None,
        allow_restart_retry: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if self._needs_scene_restore and op in _SCENE_DEPENDENT_OPS:
                raise WorkerCrashedError(
                    "WORKER_RESTARTED_NO_SCENE_CALLBACK",
                    f"Worker restarted and scene state was not restored; refusing {op!r} against an empty renderer.",
                )
            rid = request_id or uuid.uuid4().hex
            try:
                resp = self.raw_request(op, payload, request_id=rid, timeout_s=timeout_s)
                raise_for_error(resp)
                if op == "clear_scene":
                    self._needs_scene_restore = False
                return resp
            except WorkerCrashedError:
                if not self._auto_restart or not allow_restart_retry or self._closed:
                    raise
                self._restart_worker()
                # Never silently retry scene-dependent ops against an empty fresh renderer (Codex M2 P1-7)
                if self._needs_scene_restore and op in _SCENE_DEPENDENT_OPS:
                    raise WorkerCrashedError(
                        "WORKER_RESTARTED_NO_SCENE_CALLBACK",
                        f"Worker crashed and restarted during {op!r}; provide on_reconnect to restore scene state.",
                    )
                resp = self.raw_request(op, payload, request_id=rid, timeout_s=timeout_s)
                raise_for_error(resp)
                if op == "clear_scene":
                    self._needs_scene_restore = False
                return resp

    def ping(self) -> dict[str, Any]:
        return self._call("ping")

    def device_info(self) -> dict[str, Any]:
        return self._call("device_info")["result"]

    def stats(self) -> dict[str, Any]:
        return self._call("stats")["result"]

    def reset_stats(self) -> None:
        self._call("reset_stats")

    def reset_history(self, camera_id: str = "") -> None:
        self._call("reset_history", {"camera_id": camera_id})

    def clear_scene(self) -> None:
        self._call("clear_scene")

    def set_mock_delay(self, delay_s: float) -> None:
        self._call("set_mock_delay", {"delay_s": float(delay_s)})

    def create_texture(self, pixels: np.ndarray, srgb: bool = True) -> int:
        return int(self._call("create_texture", {"pixels": _encode_ndarray(pixels), "srgb": bool(srgb)})["result"])

    def update_texture(self, tex_id: int, pixels: np.ndarray) -> None:
        self._call("update_texture", {"tex_id": int(tex_id), "pixels": _encode_ndarray(pixels)})

    def create_material(self, spec: dict[str, Any]) -> int:
        return int(self._call("create_material", {"spec": spec})["result"])

    def load_glb(self, path: str) -> list[int]:
        return [int(x) for x in self._call("load_glb", {"path": str(path)})["result"]]

    def add_mesh(
        self,
        positions: np.ndarray,
        indices: np.ndarray,
        normals: np.ndarray | None,
        uvs: np.ndarray | None,
        material_id: int,
        dynamic: bool = False,
    ) -> int:
        payload: dict[str, Any] = {
            "positions": _encode_ndarray(np.asarray(positions, dtype=np.float32)),
            "indices": _encode_ndarray(np.asarray(indices, dtype=np.uint32)),
            "material_id": int(material_id),
            "dynamic": bool(dynamic),
        }
        if normals is not None:
            payload["normals"] = _encode_ndarray(np.asarray(normals, dtype=np.float32))
        if uvs is not None:
            payload["uvs"] = _encode_ndarray(np.asarray(uvs, dtype=np.float32))
        return int(self._call("add_mesh", payload)["result"])

    def add_instance(self, mesh_id: int, matrix: np.ndarray, visible: bool = True) -> int:
        return int(
            self._call(
                "add_instance",
                {
                    "mesh_id": int(mesh_id),
                    "matrix": _encode_ndarray(np.asarray(matrix, dtype=np.float32)),
                    "visible": bool(visible),
                },
            )["result"]
        )

    def set_instance_transforms(self, handles: np.ndarray, matrices: np.ndarray) -> None:
        self._call(
            "set_instance_transforms",
            {
                "handles": _encode_ndarray(np.asarray(handles, dtype=np.uint64)),
                "matrices": _encode_ndarray(np.asarray(matrices, dtype=np.float32)),
            },
        )

    def set_instance_visible(self, inst_id: int, visible: bool) -> None:
        self._call("set_instance_visible", {"inst_id": int(inst_id), "visible": bool(visible)})

    def update_mesh_vertices(
        self, mesh_id: int, positions: np.ndarray, normals: np.ndarray | None = None
    ) -> None:
        payload: dict[str, Any] = {
            "mesh_id": int(mesh_id),
            "positions": _encode_ndarray(np.asarray(positions, dtype=np.float32)),
        }
        if normals is not None:
            payload["normals"] = _encode_ndarray(np.asarray(normals, dtype=np.float32))
        self._call("update_mesh_vertices", payload)

    def update_mesh_geometry(
        self,
        mesh_id: int,
        positions: np.ndarray,
        indices: np.ndarray,
        normals: np.ndarray | None = None,
        active_triangle_count: int = -1,
        topology_changed: bool = True,
    ) -> None:
        payload: dict[str, Any] = {
            "mesh_id": int(mesh_id),
            "positions": _encode_ndarray(np.asarray(positions, dtype=np.float32)),
            "indices": _encode_ndarray(np.asarray(indices, dtype=np.uint32)),
            "active_triangle_count": int(active_triangle_count),
            "topology_changed": bool(topology_changed),
        }
        if normals is not None:
            payload["normals"] = _encode_ndarray(np.asarray(normals, dtype=np.float32))
        self._call("update_mesh_geometry", payload)

    def remove_mesh(self, mesh_id: int) -> None:
        self._call("remove_mesh", {"mesh_id": int(mesh_id)})

    def remove_instance(self, inst_id: int) -> None:
        self._call("remove_instance", {"inst_id": int(inst_id)})

    def set_lights(self, lights: list[dict[str, Any]]) -> None:
        self._call("set_lights", {"lights": lights})

    def set_environment(self, env: dict[str, Any]) -> None:
        self._call("set_environment", {"env": env})

    def set_tonemap(self, tonemap: dict[str, Any]) -> None:
        self._call("set_tonemap", {"tonemap": tonemap})

    @contextmanager
    def render_views_shm(
        self,
        views: list[dict[str, Any]],
        budget: dict[str, Any] | None = None,
        *,
        aovs: list[str] | tuple[str, ...] = (),
        timeout_ms: int | None = None,
        request_id: str | None = None,
    ) -> Iterator[tuple[list[np.ndarray], dict[str, Any]]]:
        """Zero-copy SHM render context (RGB + typed AOVs); guarantees explicit SHM ACK on exit.

        Important lifetime contract:
            The yielded ``frames`` and ``meta["aovs"]`` NumPy arrays are direct views backed
            by the worker's POSIX/Windows shared-memory buffer. They are valid **only** inside
            the ``with`` block; callers that retain arrays after exiting the context manager
            must copy them (or use :meth:`render_views`, which copies automatically).
        """
        payload = {
            "views": views,
            "budget": budget or {},
            "aovs": list(aovs),
            "timeout_ms": timeout_ms,
        }
        rpc_timeout = None if timeout_ms is None else max(2.0, timeout_ms / 1000.0 + 2.0)
        resp = self._call("render_views_shm", payload, request_id=request_id, timeout_s=rpc_timeout)
        res = resp["result"]
        if sys.version_info >= (3, 13):
            shm = shared_memory.SharedMemory(name=res["shm_name"], create=False, track=False)
        else:
            shm = shared_memory.SharedMemory(name=res["shm_name"], create=False)
            if os.name == "posix":
                # Worker owns and unlinks SHM slots; detach from this client's resource_tracker
                # so an independent external client exiting cannot unlink worker-owned segments.
                try:
                    from multiprocessing import resource_tracker

                    resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
                except Exception:
                    pass
        frames: list[np.ndarray] = []
        aov_views: list[dict[str, np.ndarray]] = [{} for _ in res["frame_specs"]]
        try:
            frames = [
                np.ndarray(
                    (fs["height"], fs["width"], 3),
                    dtype=np.uint8,
                    buffer=shm.buf,
                    offset=fs["offset"],
                )
                for fs in res["frame_specs"]
            ]
            for spec in res.get("aov_specs", []):
                aov_views[spec["view_index"]][spec["name"]] = np.ndarray(
                    tuple(spec["shape"]),
                    dtype=np.dtype(spec["dtype"]),
                    buffer=shm.buf,
                    offset=spec["offset"],
                )
            meta = {
                "aovs": aov_views,
                "timeline_value": res["timeline_value"],
                "timing": res["timing"],
                "slot_id": res["slot_id"],
                "shm_name": res["shm_name"],
                "idempotent_replay": bool(resp.get("idempotent_replay", False)),
            }
            yield frames, meta
        finally:
            frames.clear()
            for d in aov_views:
                d.clear()
            aov_views.clear()
            try:
                shm.close()
            except Exception:
                pass
            if not self._closed:
                try:
                    self._call(
                        "ack_shm",
                        {"slot_id": res["slot_id"], "ack_token": res["ack_token"]},
                        allow_restart_retry=False,
                    )
                except Exception:
                    pass

    def render_views(
        self,
        views: list[dict[str, Any]],
        budget: dict[str, Any] | None = None,
        *,
        aovs: list[str] | tuple[str, ...] = (),
        timeout_ms: int | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        with self.render_views_shm(
            views, budget, aovs=aovs, timeout_ms=timeout_ms, request_id=request_id
        ) as (frames, meta):
            copied = [f.copy() for f in frames]
            copied_aovs = [{k: v.copy() for k, v in d.items()} for d in meta["aovs"]]
        out = dict(meta)
        out["rgb"] = copied
        out["aovs"] = copied_aovs
        return out

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._sock is not None:
                try:
                    close_op = "release_lease" if self._external_endpoint else "shutdown"
                    send_frame(
                        self._sock,
                        {
                            "protocol_version": PROTOCOL_VERSION,
                            "session_lease": self._lease,
                            "auth_token": self._auth_token,
                            "request_id": uuid.uuid4().hex,
                            "op": close_op,
                            "payload": {},
                        },
                    )
                    recv_frame(self._sock)
                except Exception:
                    pass
            if self._proc is not None:
                try:
                    self._proc.wait(timeout=3.0)
                except Exception:
                    pass
            self._kill_proc()

    def __enter__(self) -> SimOpticaServiceClient:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
