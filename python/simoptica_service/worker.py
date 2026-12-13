# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0

"""Resident worker process for simoptica_service (single-lease, idempotent, zero-copy SHM + AOVs)."""

from __future__ import annotations

import argparse
import atexit
import base64
from collections import OrderedDict
import dataclasses
import hashlib
import hmac
import json
from multiprocessing import shared_memory
import os
import signal
import socket
import sys
import time
from typing import Any
import uuid

import numpy as np

from .protocol import (
    PROTOCOL_VERSION,
    PartialFrameTimeoutError,
    recv_frame,
    send_frame,
)

MAX_VIEW_DIM = 8192
MAX_VIEWS_PER_BATCH = 16
MAX_SHM_BYTES = 256 * 1024 * 1024  # 256 MiB aggregate SHM quota per batch
MAX_RENDER_REPLAY_ENTRIES = 16


@dataclasses.dataclass
class ShmSlot:
    slot_id: int
    shm: shared_memory.SharedMemory
    size_bytes: int
    in_use: bool = False
    ack_token: str = ""
    deadline: float = 0.0


class _ShmPool:
    """Manages worker-owned shared memory slots with generation-safe reclamation & zero leaks."""

    def __init__(self, slot_count: int = 2, ack_timeout_s: float = 30.0) -> None:
        self._slot_count = max(1, int(slot_count))
        self._ack_timeout_s = float(ack_timeout_s)
        self._slots: list[ShmSlot] = []
        self._pid = os.getpid()
        self._gen = 0

    def _new_segment(self, slot_id: int, size_bytes: int) -> ShmSlot:
        self._gen += 1
        name = f"simoptica_shm_{self._pid}_{slot_id}_{self._gen}"
        shm = shared_memory.SharedMemory(name=name, create=True, size=size_bytes)
        return ShmSlot(slot_id=slot_id, shm=shm, size_bytes=size_bytes)

    def _reclaim_expired(self) -> None:
        now = time.monotonic()
        for idx, slot in enumerate(self._slots):
            if slot.in_use and slot.deadline > 0.0 and now >= slot.deadline:
                # Never overwrite a potentially mapped expired segment: unlink & mint fresh generation (Codex M2 P1-3)
                size = slot.size_bytes
                self._destroy_slot(slot)
                self._slots[idx] = self._new_segment(slot.slot_id, size)

    def acquire(self, required_bytes: int) -> ShmSlot:
        self._reclaim_expired()
        required_bytes = max(4096, int(required_bytes))
        if required_bytes > MAX_SHM_BYTES:
            raise ValueError(f"SHM request {required_bytes} bytes exceeds quota {MAX_SHM_BYTES}.")

        for idx, slot in enumerate(self._slots):
            if not slot.in_use:
                if slot.size_bytes < required_bytes:
                    self._destroy_slot(slot)
                    slot = self._new_segment(idx, required_bytes)
                    self._slots[idx] = slot
                slot.in_use = True
                slot.ack_token = uuid.uuid4().hex
                slot.deadline = 0.0  # Armed ONLY after rendering finishes (Codex M2 P1-3)
                return slot

        if len(self._slots) < self._slot_count:
            idx = len(self._slots)
            slot = self._new_segment(idx, required_bytes)
            slot.in_use = True
            slot.ack_token = uuid.uuid4().hex
            slot.deadline = 0.0
            self._slots.append(slot)
            return slot

        raise RuntimeError("SHM_BUSY: All shared memory slots are awaiting client ACK.")

    def arm_deadline(self, slot: ShmSlot) -> None:
        slot.deadline = time.monotonic() + self._ack_timeout_s

    def ack(self, slot_id: int, ack_token: str) -> bool:
        for slot in self._slots:
            if slot.slot_id == slot_id:
                if not slot.in_use:
                    return True
                if slot.ack_token != ack_token:
                    return False
                slot.in_use = False
                slot.ack_token = ""
                slot.deadline = 0.0
                return True
        return False

    def release_all_in_use(self) -> None:
        for idx, slot in enumerate(self._slots):
            if slot.in_use:
                size = slot.size_bytes
                self._destroy_slot(slot)
                self._slots[idx] = self._new_segment(slot.slot_id, size)

    def in_use_count(self) -> int:
        self._reclaim_expired()
        return sum(1 for s in self._slots if s.in_use)

    def active_names(self) -> list[str]:
        return [s.shm.name for s in self._slots]

    @staticmethod
    def _destroy_slot(slot: ShmSlot) -> None:
        try:
            slot.shm.close()
        except Exception:
            pass
        try:
            slot.shm.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass

    def close_all(self) -> None:
        for slot in self._slots:
            self._destroy_slot(slot)
        self._slots.clear()


class MockRendererBackend:
    """Deterministic CPU mock backend for service protocol, timeout drain, and crash tests."""

    def __init__(self) -> None:
        self._frames = 0
        self._history: dict[str, int] = {}
        self._delay_s = 0.0
        self._pending_cancelled = 0
        self._textures: dict[int, tuple[int, int, int]] = {}
        self._next_id = 1
        self._closed = False

    def close(self) -> None:
        self._closed = True

    def device_info(self) -> dict[str, Any]:
        return {
            "device_name": "SimOptica-Mock-CPU",
            "driver_version": "0.0",
            "gpu_uuid_hex": "0" * 32,
            "has_dlss_rr": False,
            "validation_enabled": False,
            "sync_validation_enabled": False,
            "validation_error_count": 0,
        }

    def stats(self) -> dict[str, Any]:
        return {
            "output_frames": self._frames,
            "path_samples": self._frames,
            "dlss_evaluations": 0,
            "history_commits": self._frames,
            "dynamic_blas_refits": 0,
            "dynamic_blas_builds": 0,
            "pending_cancelled": self._pending_cancelled,
        }

    def reset_stats(self) -> None:
        self._frames = 0

    def reset_history(self, camera_id: str = "") -> None:
        if not camera_id:
            self._history.clear()
        else:
            self._history.pop(camera_id, None)

    def clear_scene(self) -> None:
        self._textures.clear()
        self._history.clear()

    def set_mock_delay(self, delay_s: float) -> None:
        self._delay_s = max(0.0, float(delay_s))

    def create_texture(self, arr: np.ndarray, srgb: bool = True) -> int:
        tid = self._next_id
        self._next_id += 1
        self._textures[tid] = tuple(int(x) for x in arr.shape)
        return tid

    def update_texture(self, tex_id: int, arr: np.ndarray) -> None:
        self._textures[int(tex_id)] = tuple(int(x) for x in arr.shape)

    def create_material(self, spec: dict[str, Any]) -> int:
        del spec
        mid = self._next_id
        self._next_id += 1
        return mid

    def load_glb(self, path: str) -> list[int]:
        del path
        mid = self._next_id
        self._next_id += 1
        return [mid]

    def add_mesh(self, positions, indices, normals, uvs, material_id: int, dynamic: bool = False) -> int:
        del positions, indices, normals, uvs, material_id, dynamic
        mid = self._next_id
        self._next_id += 1
        return mid

    def add_instance(self, mesh_id: int, matrix: np.ndarray, visible: bool = True) -> int:
        del mesh_id, matrix, visible
        iid = self._next_id
        self._next_id += 1
        return iid

    def set_instance_transforms(self, handles: np.ndarray, matrices: np.ndarray) -> None:
        del handles, matrices

    def set_instance_visible(self, inst_id: int, visible: bool) -> None:
        del inst_id, visible

    def update_mesh_vertices(self, mesh_id: int, positions: np.ndarray, normals: np.ndarray | None = None) -> None:
        del mesh_id, positions, normals

    def update_mesh_geometry(
        self,
        mesh_id: int,
        positions: np.ndarray,
        indices: np.ndarray,
        normals: np.ndarray | None = None,
        active_triangle_count: int = -1,
        topology_changed: bool = True,
    ) -> None:
        del mesh_id, positions, indices, normals, active_triangle_count, topology_changed

    def remove_mesh(self, mesh_id: int) -> None:
        del mesh_id

    def remove_instance(self, inst_id: int) -> None:
        del inst_id

    def set_lights(self, lights: list[dict[str, Any]]) -> None:
        del lights

    def set_environment(self, env_dict: dict[str, Any]) -> None:
        del env_dict

    def set_tonemap(self, tm_dict: dict[str, Any]) -> None:
        del tm_dict

    def render_views_into(
        self,
        views: list[dict[str, Any]],
        budget: dict[str, Any],
        out_buffers: list[np.ndarray],
        aovs: list[str],
        timeout_ms: int | None = None,
    ) -> dict[str, Any]:
        if timeout_ms is not None and int(timeout_ms) < 0:
            raise ValueError("timeout_ms must be >= 0 or None.")
        if self._delay_s > 0.0:
            if timeout_ms is not None and self._delay_s * 1000.0 > timeout_ms:
                time.sleep(min(self._delay_s, max(0.001, timeout_ms / 1000.0)))
                self._pending_cancelled += 1
                raise TimeoutError("Mock GPU render timed out; pending ticket cancelled.")
            time.sleep(self._delay_s)

        aov_out: list[dict[str, np.ndarray]] = []
        for idx, (v, buf) in enumerate(zip(views, out_buffers)):
            cid = str(v.get("camera_id", f"cam{idx}"))
            h = self._history.get(cid, 0) + 1
            self._history[cid] = h
            self._frames += 1
            val = (self._frames * 17 + idx * 31) % 251 + 1
            buf[..., 0] = val
            buf[..., 1] = (val * 2) % 255
            buf[..., 2] = (h * 13) % 255
            view_aovs: dict[str, np.ndarray] = {}
            H, W = buf.shape[0], buf.shape[1]
            for name in aovs:
                if name == "depth":
                    view_aovs[name] = np.full((H, W), 2.5 + idx, dtype=np.float32)
                elif name == "motion":
                    view_aovs[name] = np.zeros((H, W, 2), dtype=np.float32)
                else:
                    view_aovs[name] = np.full((H, W, 4), val / 255.0, dtype=np.float32)
            aov_out.append(view_aovs)
        return {
            "aovs": aov_out,
            "timeline_value": self._frames,
            "timing": {"total_ms": self._delay_s * 1000.0, "view_count": len(views)},
        }


class SimOpticaRendererBackend:
    """Real GPU backend wrapping simoptica.Renderer with zero-copy render_views_into & async timeout drain."""

    def __init__(self, config_dict: dict[str, Any]) -> None:
        native_dir = os.environ.get("SIMOPTICA_NATIVE_DIR")
        if native_dir and os.path.isdir(native_dir):
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(native_dir)
            if native_dir not in sys.path:
                sys.path.insert(0, native_dir)
        import simoptica

        self._simoptica = simoptica
        cfg = simoptica.RendererConfig()
        if "cuda_device" in config_dict:
            cfg.cuda_device = int(config_dict["cuda_device"])
        if "width" in config_dict:
            cfg.width = int(config_dict["width"])
        if "height" in config_dict:
            cfg.height = int(config_dict["height"])
        if "require_dlss" in config_dict:
            cfg.require_dlss = bool(config_dict["require_dlss"])
        if "enable_validation" in config_dict:
            cfg.enable_validation = bool(config_dict["enable_validation"])
        if "enable_cuda_interop" in config_dict:
            cfg.enable_cuda_interop = bool(config_dict["enable_cuda_interop"])
        if "missing_normal_mode" in config_dict:
            raw_mnm = config_dict["missing_normal_mode"]
            if isinstance(raw_mnm, int):
                cfg.missing_normal_mode = simoptica.MissingNormalMode(raw_mnm)
            else:
                cfg.missing_normal_mode = getattr(simoptica.MissingNormalMode, str(raw_mnm).upper())
        if "missing_normal_crease_deg" in config_dict:
            cfg.missing_normal_crease_deg = float(config_dict["missing_normal_crease_deg"])
        if config_dict.get("shader_dir"):
            cfg.shader_dir = str(config_dict["shader_dir"])
        if config_dict.get("pipeline_cache_dir"):
            cfg.pipeline_cache_dir = str(config_dict["pipeline_cache_dir"])
        if config_dict.get("ngx_data_dir"):
            cfg.ngx_data_dir = str(config_dict["ngx_data_dir"])
        denoiser_name = str(config_dict.get("denoiser", "OFF")).upper()
        cfg.denoiser = (
            simoptica.DenoiserMode.DLSS_RR if denoiser_name == "DLSS_RR" else simoptica.DenoiserMode.OFF
        )
        self._r = simoptica.Renderer(cfg)

    def close(self) -> None:
        if self._r is not None and not self._r.is_closed:
            self._r.close()

    def device_info(self) -> dict[str, Any]:
        di = self._r.device_info()
        return {
            "device_name": di.device_name,
            "driver_version": di.driver_version,
            "gpu_uuid_hex": di.gpu_uuid_hex,
            "has_dlss_rr": di.has_dlss_rr,
            "validation_enabled": di.validation_enabled,
            "sync_validation_enabled": di.sync_validation_enabled,
            "validation_error_count": di.validation_error_count,
        }

    def stats(self) -> dict[str, Any]:
        st = self._r.stats()
        return {
            "output_frames": st.output_frames,
            "path_samples": st.path_samples,
            "dlss_evaluations": st.dlss_evaluations,
            "history_commits": st.history_commits,
            "dynamic_blas_refits": st.dynamic_blas_refits,
            "dynamic_blas_builds": st.dynamic_blas_builds,
        }

    def reset_stats(self) -> None:
        self._r.reset_stats()

    def reset_history(self, camera_id: str = "") -> None:
        self._r.reset_history(camera_id)

    def clear_scene(self) -> None:
        self._r.clear_scene()

    def create_texture(self, arr: np.ndarray, srgb: bool = True) -> int:
        return int(self._r.create_texture(arr, srgb=srgb))

    def update_texture(self, tex_id: int, arr: np.ndarray) -> None:
        self._r.update_texture(int(tex_id), arr)

    def create_material(self, spec_dict: dict[str, Any]) -> int:
        simoptica = self._simoptica
        ms = simoptica.MaterialSpec()
        for k in (
            "base_color",
            "emissive",
            "metallic",
            "roughness",
            "ior",
            "transmission",
            "specular_color",
            "specular_factor",
            "attenuation_color",
            "attenuation_distance",
            "clearcoat_factor",
            "clearcoat_roughness",
            "normal_scale",
            "occlusion_strength",
            "alpha_cutoff",
            "double_sided",
            "max_surface_index",
            "base_color_texture",
            "normal_texture",
            "metallic_roughness_texture",
            "emissive_texture",
            "occlusion_texture",
            "transmission_texture",
            "clearcoat_texture",
            "clearcoat_roughness_texture",
        ):
            if k in spec_dict:
                setattr(ms, k, spec_dict[k])
        if "alpha_mode" in spec_dict:
            am = str(spec_dict["alpha_mode"]).upper()
            ms.alpha_mode = getattr(simoptica.AlphaMode, am)
        return int(self._r.create_material(ms))

    def load_glb(self, path: str) -> list[int]:
        return [int(x) for x in self._r.load_glb(path)]

    def add_mesh(
        self,
        positions: np.ndarray,
        indices: np.ndarray,
        normals: np.ndarray | None,
        uvs: np.ndarray | None,
        material_id: int,
        dynamic: bool = False,
    ) -> int:
        return int(
            self._r.add_mesh(positions, indices, normals, uvs, int(material_id), dynamic=bool(dynamic))
        )

    def add_instance(self, mesh_id: int, matrix: np.ndarray, visible: bool = True) -> int:
        return int(self._r.add_instance(int(mesh_id), matrix, visible=bool(visible)))

    def set_instance_transforms(self, handles: np.ndarray, matrices: np.ndarray) -> None:
        self._r.set_instance_transforms(handles, matrices)

    def set_instance_visible(self, inst_id: int, visible: bool) -> None:
        self._r.set_instance_visible(int(inst_id), bool(visible))

    def update_mesh_vertices(
        self, mesh_id: int, positions: np.ndarray, normals: np.ndarray | None = None
    ) -> None:
        self._r.update_mesh_vertices(int(mesh_id), positions, normals)

    def update_mesh_geometry(
        self,
        mesh_id: int,
        positions: np.ndarray,
        indices: np.ndarray,
        normals: np.ndarray | None = None,
        active_triangle_count: int = -1,
        topology_changed: bool = True,
    ) -> None:
        self._r.update_mesh_geometry(
            int(mesh_id),
            positions,
            indices,
            normals,
            active_triangle_count=int(active_triangle_count),
            topology_changed=bool(topology_changed),
        )

    def remove_mesh(self, mesh_id: int) -> None:
        self._r.remove_mesh(int(mesh_id))

    def remove_instance(self, inst_id: int) -> None:
        self._r.remove_instance(int(inst_id))

    def set_lights(self, lights: list[dict[str, Any]]) -> None:
        simoptica = self._simoptica
        out = []
        for ld in lights:
            ls = simoptica.LightSpec()
            if "type" in ld:
                raw_t = ld["type"]
                if isinstance(raw_t, int):
                    ls.type = simoptica.LightType(raw_t)
                else:
                    ls.type = getattr(simoptica.LightType, str(raw_t).upper())
            for k in (
                "position",
                "direction",
                "rotation_deg",
                "use_euler",
                "color",
                "intensity",
                "radius",
                "range",
                "attenuation_mode",
                "inner_cone_deg",
                "outer_cone_deg",
                "enabled",
            ):
                if k in ld:
                    setattr(ls, k, ld[k])
            out.append(ls)
        self._r.set_lights(out)

    def set_environment(self, env_dict: dict[str, Any]) -> None:
        env = self._simoptica.EnvironmentSpec()
        for k in ("ambient_color", "ambient_intensity", "sky_zenith", "sky_horizon", "sky_ground", "enabled"):
            if k in env_dict:
                setattr(env, k, env_dict[k])
        self._r.set_environment(env)

    def set_tonemap(self, tm_dict: dict[str, Any]) -> None:
        tm = self._simoptica.TonemapSpec()
        if "method" in tm_dict:
            raw_m = tm_dict["method"]
            if isinstance(raw_m, int):
                tm.method = self._simoptica.TonemapMethod(raw_m)
            else:
                tm.method = getattr(self._simoptica.TonemapMethod, str(raw_m).upper())
        for k in (
            "exposure",
            "exposure_is_ev",
            "temperature",
            "tint",
            "brightness",
            "contrast",
            "saturation",
            "vignette",
            "active",
        ):
            if k in tm_dict:
                setattr(tm, k, tm_dict[k])
        self._r.set_tonemap(tm)

    def render_views_into(
        self,
        views: list[dict[str, Any]],
        budget: dict[str, Any],
        out_buffers: list[np.ndarray],
        aovs: list[str],
        timeout_ms: int | None = None,
    ) -> dict[str, Any]:
        # Validate timeout_ms BEFORE submission so invalid args never strand a pending ticket (Codex M2 P1-5)
        if timeout_ms is not None and int(timeout_ms) < 0:
            raise ValueError("timeout_ms must be >= 0 or None.")

        simoptica = self._simoptica
        cam_specs = []
        for v in views:
            cs = simoptica.CameraSpec()
            cs.camera_id = str(v.get("camera_id", "cam0"))
            cs.width = int(v["width"])
            cs.height = int(v["height"])
            cs.fx = float(v.get("fx", 900.0))
            cs.fy = float(v.get("fy", 900.0))
            cs.cx = float(v.get("cx", cs.width * 0.5))
            cs.cy = float(v.get("cy", cs.height * 0.5))
            cs.skew = float(v.get("skew", 0.0))
            cs.near_plane = float(v.get("near_plane", 0.02))
            cs.far_plane = float(v.get("far_plane", 100.0))
            cs.reset_history = bool(v.get("reset_history", False))
            if "pose_row_major" in v:
                cs.set_pose_row_major(np.asarray(v["pose_row_major"], dtype=np.float32).reshape(4, 4))
            elif "world_from_camera" in v:
                cs.world_from_camera = [float(x) for x in v["world_from_camera"]]
            if v.get("response_lut_b64"):
                lut = np.frombuffer(base64.b64decode(v["response_lut_b64"]), dtype=np.uint8)
                cs.set_response_lut(lut)
            cam_specs.append(cs)

        rb = simoptica.RenderBudget()
        rb.direct_samples = int(budget.get("direct_samples", 1))
        rb.indirect_samples = int(budget.get("indirect_samples", 4))
        rb.max_surface_index = int(budget.get("max_surface_index", 1))
        if "max_diffuse_bounces" in budget:
            rb.max_diffuse_bounces = int(budget["max_diffuse_bounces"])
        rb.seed_salt = int(budget.get("seed_salt", 0))
        rb.enable_jitter = bool(budget.get("enable_jitter", False))
        rb.use_rt_pipeline_indirect = bool(budget.get("use_rt_pipeline_indirect", False))
        dn = str(budget.get("denoiser", "OFF")).upper()
        rb.denoiser = simoptica.DenoiserMode.DLSS_RR if dn == "DLSS_RR" else simoptica.DenoiserMode.OFF

        if timeout_ms is not None:
            ticket = self._r.submit_views(cam_specs, rb, aovs)
            try:
                res = self._r.collect_into(ticket, out_buffers, timeout_ms=int(timeout_ms))
            except BaseException:
                # Drain/cancel on EVERY post-submit error, not only TimeoutError (Codex M2 P1-5)
                try:
                    self._r.cancel_pending()
                except Exception:
                    pass
                raise
        else:
            res = self._r.render_views_into(cam_specs, rb, out_buffers, aovs)

        t = res["timing"]
        return {
            "aovs": res["aovs"],
            "timeline_value": int(res["timeline_value"]),
            "timing": {
                "prepare_ms": float(t.prepare_ms),
                "record_pre_ngx_ms": float(t.record_pre_ngx_ms),
                "ngx_evaluate_cpu_ms": float(t.ngx_evaluate_cpu_ms),
                "record_post_ngx_ms": float(t.record_post_ngx_ms),
                "queue_submit_ms": float(t.queue_submit_ms),
                "gpu_wait_ms": float(t.gpu_wait_ms),
                "readback_copy_ms": float(t.readback_copy_ms),
                "total_ms": float(t.total_ms),
                "view_count": int(t.view_count),
                "dlss_executed": bool(t.dlss_executed),
            },
        }


def _decode_ndarray(desc: dict[str, Any]) -> np.ndarray:
    raw = base64.b64decode(desc["data_b64"])
    arr = np.frombuffer(raw, dtype=np.dtype(desc["dtype"])).reshape(tuple(desc["shape"]))
    return np.ascontiguousarray(arr)


def _aov_channels(name: str) -> int:
    if name == "depth":
        return 1
    if name == "motion":
        return 2
    if name in ("hdr", "base_color", "diffuse_albedo", "normal_roughness", "material", "irradiance"):
        return 4
    raise ValueError(f"Unsupported AOV name: {name}")


class SimOpticaServiceWorker:
    """Single-threaded event server owning Renderer + SHM pool + session lease."""

    def __init__(
        self,
        backend_name: str = "simoptica",
        renderer_config: dict[str, Any] | None = None,
        shm_slots: int = 2,
        ack_timeout_s: float = 30.0,
        idempotency_limit: int = 256,
        auth_token: str | None = None,
    ) -> None:
        self._backend_name = backend_name
        self._renderer_config = renderer_config or {}
        self._shm_pool = _ShmPool(slot_count=shm_slots, ack_timeout_s=ack_timeout_s)
        self._idempotency_limit = max(16, int(idempotency_limit))
        self._idempotency: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._render_snapshots: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        self._auth_token = auth_token if auth_token is not None else os.environ.get("SIMOPTICA_SERVICE_AUTH_TOKEN", "")
        self._lease: str | None = None
        self._lease_epoch = 0
        self._running = True

        if backend_name == "mock":
            self._backend: Any = MockRendererBackend()
        else:
            self._backend = SimOpticaRendererBackend(self._renderer_config)

    def close(self) -> None:
        self._running = False
        try:
            self._shm_pool.close_all()
        finally:
            try:
                self._backend.close()
            except Exception:
                pass

    def _auth_ok(self, provided: Any) -> bool:
        if not self._auth_token:
            return True
        return isinstance(provided, str) and hmac.compare_digest(provided, self._auth_token)

    def _cache_put(self, key: tuple[str, str], op: str, payload_hash: str, resp: dict[str, Any], snapshot: bytes | None = None) -> None:
        self._idempotency[key] = {"op": op, "payload_hash": payload_hash, "resp": dict(resp)}
        self._idempotency.move_to_end(key)
        while len(self._idempotency) > self._idempotency_limit:
            old_key, _ = self._idempotency.popitem(last=False)
            self._render_snapshots.pop(old_key, None)
        if snapshot is not None:
            self._render_snapshots[key] = snapshot
            self._render_snapshots.move_to_end(key)
            while len(self._render_snapshots) > MAX_RENDER_REPLAY_ENTRIES:
                self._render_snapshots.popitem(last=False)

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("request_id")
        pv = req.get("protocol_version")
        if pv != PROTOCOL_VERSION:
            return {
                "ok": False,
                "protocol_version": PROTOCOL_VERSION,
                "request_id": req_id,
                "error_code": "PROTOCOL_VERSION_MISMATCH",
                "error": f"Expected protocol_version={PROTOCOL_VERSION}, got {pv!r}",
            }

        op = str(req.get("op", ""))
        payload = req.get("payload") or {}
        lease = req.get("session_lease")
        auth = req.get("auth_token")

        if op == "ping":
            return {
                "ok": True,
                "protocol_version": PROTOCOL_VERSION,
                "request_id": req_id,
                "pid": os.getpid(),
                "lease_active": self._lease is not None,
                "shm_in_use": self._shm_pool.in_use_count(),
                "shm_names": self._shm_pool.active_names(),
            }

        if op == "acquire_lease":
            if not self._auth_ok(auth):
                return {
                    "ok": False,
                    "protocol_version": PROTOCOL_VERSION,
                    "request_id": req_id,
                    "error_code": "UNAUTHORIZED",
                    "error": "Invalid auth_token for acquire_lease.",
                }
            force = bool(payload.get("force", False))
            if self._lease is not None and not force:
                return {
                    "ok": False,
                    "protocol_version": PROTOCOL_VERSION,
                    "request_id": req_id,
                    "error_code": "LEASE_MISMATCH",
                    "error": "A session lease is already active; pass force=True to take over.",
                }
            self._lease_epoch += 1
            self._lease = f"lease-{os.getpid()}-{self._lease_epoch}-{uuid.uuid4().hex[:8]}"
            self._idempotency.clear()
            self._render_snapshots.clear()
            self._shm_pool.release_all_in_use()
            return {
                "ok": True,
                "protocol_version": PROTOCOL_VERSION,
                "request_id": req_id,
                "session_lease": self._lease,
                "lease_epoch": self._lease_epoch,
            }

        if op == "shutdown":
            # Fence shutdown behind auth_token or active session_lease (Codex M2 P1-8)
            if not self._auth_ok(auth) and (self._lease is None or lease != self._lease):
                return {
                    "ok": False,
                    "protocol_version": PROTOCOL_VERSION,
                    "request_id": req_id,
                    "error_code": "LEASE_MISMATCH",
                    "error": "Shutdown requires valid auth_token or active session_lease.",
                }
            self._running = False
            return {"ok": True, "protocol_version": PROTOCOL_VERSION, "request_id": req_id}

        # All remaining operations require a valid active session lease
        if self._lease is None or lease != self._lease:
            return {
                "ok": False,
                "protocol_version": PROTOCOL_VERSION,
                "request_id": req_id,
                "error_code": "LEASE_MISMATCH",
                "error": "Invalid or fenced session_lease.",
            }

        payload_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        # Request idempotency check with payload conflict detection & safe SHM replay (Codex M2 P1-3)
        idem_key = (self._lease, str(req_id)) if req_id else None
        if idem_key is not None and idem_key in self._idempotency:
            entry = self._idempotency[idem_key]
            if entry["op"] != op or entry["payload_hash"] != payload_hash:
                return {
                    "ok": False,
                    "protocol_version": PROTOCOL_VERSION,
                    "request_id": req_id,
                    "error_code": "REQUEST_ID_CONFLICT",
                    "error": f"request_id {req_id!r} was previously used with different op/payload.",
                }
            if op == "render_views_shm":
                snap = self._render_snapshots.get(idem_key)
                if snap is None:
                    return {
                        "ok": False,
                        "protocol_version": PROTOCOL_VERSION,
                        "request_id": req_id,
                        "error_code": "REPLAY_EXPIRED",
                        "error": "Cached render snapshot has been evicted.",
                    }
                slot = None
                try:
                    slot = self._shm_pool.acquire(len(snap))
                    slot.shm.buf[: len(snap)] = snap
                    self._shm_pool.arm_deadline(slot)
                except Exception as exc:
                    if slot is not None:
                        try:
                            self._shm_pool.ack(slot.slot_id, slot.ack_token)
                        except Exception:
                            pass
                    err_code = "SHM_BUSY" if "SHM_BUSY" in str(exc) else "OPERATION_FAILED"
                    return {
                        "ok": False,
                        "protocol_version": PROTOCOL_VERSION,
                        "request_id": req_id,
                        "error_code": err_code,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                cached = json.loads(json.dumps(entry["resp"]))
                cached["request_id"] = req_id
                cached["idempotent_replay"] = True
                cached["result"]["shm_name"] = slot.shm.name
                cached["result"]["slot_id"] = slot.slot_id
                cached["result"]["ack_token"] = slot.ack_token
                return cached
            cached = dict(entry["resp"])
            cached["request_id"] = req_id
            cached["idempotent_replay"] = True
            return cached

        snapshot_bytes: bytes | None = None
        try:
            resp, snapshot_bytes = self._dispatch_op(op, payload)
        except TimeoutError as exc:
            return {
                "ok": False,
                "protocol_version": PROTOCOL_VERSION,
                "request_id": req_id,
                "error_code": "TIMEOUT",
                "error": str(exc),
            }
        except Exception as exc:
            return {
                "ok": False,
                "protocol_version": PROTOCOL_VERSION,
                "request_id": req_id,
                "error_code": "OPERATION_FAILED",
                "error": f"{type(exc).__name__}: {exc}",
            }

        resp["protocol_version"] = PROTOCOL_VERSION
        resp["request_id"] = req_id
        if idem_key is not None and op not in ("ack_shm", "release_lease"):
            self._cache_put(idem_key, op, payload_hash, resp, snapshot=snapshot_bytes)
        return resp

    def _dispatch_op(self, op: str, payload: dict[str, Any]) -> tuple[dict[str, Any], bytes | None]:
        b = self._backend
        if op == "release_lease":
            self._shm_pool.release_all_in_use()
            self._lease = None
            self._idempotency.clear()
            self._render_snapshots.clear()
            return {"ok": True}, None
        if op == "device_info":
            return {"ok": True, "result": b.device_info()}, None
        if op == "stats":
            return {"ok": True, "result": b.stats()}, None
        if op == "reset_stats":
            b.reset_stats()
            return {"ok": True}, None
        if op == "reset_history":
            b.reset_history(str(payload.get("camera_id", "")))
            return {"ok": True}, None
        if op == "clear_scene":
            b.clear_scene()
            return {"ok": True}, None
        if op == "set_mock_delay":
            if self._backend_name != "mock":
                raise PermissionError("set_mock_delay is only permitted in mock backend.")
            b.set_mock_delay(float(payload.get("delay_s", 0.0)))
            return {"ok": True}, None
        if op == "simulate_crash":
            # Strictly restrict crash injection to mock backend (Codex M2 P1-8)
            if self._backend_name != "mock":
                raise PermissionError("simulate_crash is forbidden in production simoptica backend.")
            os._exit(99)
        if op == "create_texture":
            arr = _decode_ndarray(payload["pixels"])
            tid = b.create_texture(arr, srgb=bool(payload.get("srgb", True)))
            return {"ok": True, "result": tid}, None
        if op == "update_texture":
            arr = _decode_ndarray(payload["pixels"])
            b.update_texture(int(payload["tex_id"]), arr)
            return {"ok": True}, None
        if op == "create_material":
            return {"ok": True, "result": b.create_material(payload["spec"])}, None
        if op == "load_glb":
            return {"ok": True, "result": b.load_glb(str(payload["path"]))}, None
        if op == "add_mesh":
            pos = _decode_ndarray(payload["positions"])
            idx = _decode_ndarray(payload["indices"])
            nrm = _decode_ndarray(payload["normals"]) if payload.get("normals") else None
            uvs = _decode_ndarray(payload["uvs"]) if payload.get("uvs") else None
            mid = b.add_mesh(pos, idx, nrm, uvs, int(payload["material_id"]), bool(payload.get("dynamic", False)))
            return {"ok": True, "result": mid}, None
        if op == "add_instance":
            mat = _decode_ndarray(payload["matrix"])
            iid = b.add_instance(int(payload["mesh_id"]), mat, bool(payload.get("visible", True)))
            return {"ok": True, "result": iid}, None
        if op == "set_instance_transforms":
            handles = _decode_ndarray(payload["handles"])
            mats = _decode_ndarray(payload["matrices"])
            b.set_instance_transforms(handles, mats)
            return {"ok": True}, None
        if op == "set_instance_visible":
            b.set_instance_visible(int(payload["inst_id"]), bool(payload["visible"]))
            return {"ok": True}, None
        if op == "update_mesh_vertices":
            pos = _decode_ndarray(payload["positions"])
            nrm = _decode_ndarray(payload["normals"]) if payload.get("normals") else None
            b.update_mesh_vertices(int(payload["mesh_id"]), pos, nrm)
            return {"ok": True}, None
        if op == "update_mesh_geometry":
            pos = _decode_ndarray(payload["positions"])
            idx = _decode_ndarray(payload["indices"])
            nrm = _decode_ndarray(payload["normals"]) if payload.get("normals") else None
            b.update_mesh_geometry(
                int(payload["mesh_id"]),
                pos,
                idx,
                nrm,
                active_triangle_count=int(payload.get("active_triangle_count", -1)),
                topology_changed=bool(payload.get("topology_changed", True)),
            )
            return {"ok": True}, None
        if op == "remove_mesh":
            b.remove_mesh(int(payload["mesh_id"]))
            return {"ok": True}, None
        if op == "remove_instance":
            b.remove_instance(int(payload["inst_id"]))
            return {"ok": True}, None
        if op == "set_lights":
            b.set_lights(payload["lights"])
            return {"ok": True}, None
        if op == "set_environment":
            b.set_environment(payload["env"])
            return {"ok": True}, None
        if op == "set_tonemap":
            b.set_tonemap(payload["tonemap"])
            return {"ok": True}, None
        if op == "ack_shm":
            ok = self._shm_pool.ack(int(payload["slot_id"]), str(payload["ack_token"]))
            if not ok:
                raise ValueError("Invalid SHM slot_id or ack_token.")
            return {"ok": True}, None
        if op == "render_views_shm":
            views = payload.get("views")
            if not isinstance(views, list) or not (1 <= len(views) <= MAX_VIEWS_PER_BATCH):
                raise ValueError(f"views must be a list of length 1..{MAX_VIEWS_PER_BATCH}.")
            budget = payload.get("budget") or {}
            aovs = list(payload.get("aovs") or [])
            timeout_ms = payload.get("timeout_ms")
            if timeout_ms is not None and int(timeout_ms) < 0:
                raise ValueError("timeout_ms must be >= 0 or None.")

            # Preflight validate dimensions, AOV names & total SHM quota BEFORE allocating SHM (Codex M2 P1-6, P1-8)
            frame_specs: list[dict[str, int]] = []
            aov_specs: list[dict[str, Any]] = []
            offset = 0
            for v in views:
                w = int(v["width"])
                h = int(v["height"])
                if not (1 <= w <= MAX_VIEW_DIM and 1 <= h <= MAX_VIEW_DIM):
                    raise ValueError(f"View dimensions ({w}, {h}) out of allowed range 1..{MAX_VIEW_DIM}.")
                nbytes = w * h * 3
                frame_specs.append({"width": w, "height": h, "offset": offset, "nbytes": nbytes})
                offset += nbytes

            for v_idx, v in enumerate(views):
                w = int(v["width"])
                h = int(v["height"])
                for aov_name in aovs:
                    ch = _aov_channels(str(aov_name))
                    # Align float32 AOV start to 4-byte boundary
                    offset = (offset + 3) & ~3
                    shape = [h, w] if ch == 1 else [h, w, ch]
                    nbytes = w * h * ch * 4
                    aov_specs.append(
                        {
                            "view_index": v_idx,
                            "name": str(aov_name),
                            "shape": shape,
                            "dtype": "float32",
                            "offset": offset,
                            "nbytes": nbytes,
                        }
                    )
                    offset += nbytes

            total_bytes = offset
            if total_bytes > MAX_SHM_BYTES:
                raise ValueError(f"Aggregate SHM payload {total_bytes} bytes exceeds quota {MAX_SHM_BYTES}.")

            slot = self._shm_pool.acquire(total_bytes)
            try:
                out_buffers: list[np.ndarray] = []
                for fs in frame_specs:
                    view_arr = np.ndarray(
                        (fs["height"], fs["width"], 3),
                        dtype=np.uint8,
                        buffer=slot.shm.buf,
                        offset=fs["offset"],
                    )
                    out_buffers.append(view_arr)
                meta = b.render_views_into(views, budget, out_buffers, aovs, timeout_ms=timeout_ms)
                # Copy requested AOVs into SHM payload region (Codex M2 P1-6)
                returned_aovs = meta.get("aovs") or []
                for spec in aov_specs:
                    v_idx = spec["view_index"]
                    aov_arr = np.ascontiguousarray(returned_aovs[v_idx][spec["name"]], dtype=np.float32)
                    dst = np.ndarray(
                        tuple(spec["shape"]),
                        dtype=np.float32,
                        buffer=slot.shm.buf,
                        offset=spec["offset"],
                    )
                    np.copyto(dst, aov_arr)
                snapshot = bytes(slot.shm.buf[:total_bytes])
                del out_buffers
            except Exception:
                self._shm_pool.ack(slot.slot_id, slot.ack_token)
                raise

            self._shm_pool.arm_deadline(slot)
            return {
                "ok": True,
                "result": {
                    "shm_name": slot.shm.name,
                    "slot_id": slot.slot_id,
                    "ack_token": slot.ack_token,
                    "frame_specs": frame_specs,
                    "aov_specs": aov_specs,
                    "timeline_value": meta["timeline_value"],
                    "timing": meta["timing"],
                },
            }, snapshot

        raise ValueError(f"Unsupported operation: {op}")

    def serve(self, host: str = "127.0.0.1", port: int = 0) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(4)
        srv.settimeout(0.5)
        actual_port = srv.getsockname()[1]

        atexit.register(self.close)

        def _handle_sig(_signum: int, _frame: Any) -> None:
            self._running = False

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_sig)
            except Exception:
                pass

        print(
            "READY " + json.dumps({"host": host, "port": actual_port, "pid": os.getpid()}),
            flush=True,
        )

        try:
            while self._running:
                try:
                    conn, _addr = srv.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    conn.settimeout(5.0)
                    while self._running:
                        try:
                            req = recv_frame(conn)
                        except PartialFrameTimeoutError:
                            # Close connection on partial-frame timeout to avoid stream desync
                            self._shm_pool.release_all_in_use()
                            break
                        except socket.timeout:
                            # Clean idle timeout between frames (0 bytes consumed)
                            continue
                        except EOFError:
                            self._shm_pool.release_all_in_use()
                            break
                        except Exception:
                            self._shm_pool.release_all_in_use()
                            break
                        resp = self.handle_request(req)
                        try:
                            send_frame(conn, resp)
                        except Exception:
                            self._shm_pool.release_all_in_use()
                            break
                        if not self._running:
                            break
        finally:
            try:
                srv.close()
            except Exception:
                pass
            self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SimOptica resident renderer service worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--backend", choices=("simoptica", "mock"), default="simoptica")
    parser.add_argument("--config-json", default="{}")
    parser.add_argument("--shm-slots", type=int, default=2)
    parser.add_argument("--ack-timeout-s", type=float, default=30.0)
    args = parser.parse_args(argv)

    worker = SimOpticaServiceWorker(
        backend_name=args.backend,
        renderer_config=json.loads(args.config_json),
        shm_slots=args.shm_slots,
        ack_timeout_s=args.ack_timeout_s,
    )
    worker.serve(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
