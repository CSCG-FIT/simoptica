# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0

"""Wire framing, error taxonomy, and dataclass codecs for simoptica_service."""

from __future__ import annotations

import json
import socket
import struct
from typing import Any

PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 64 * 1024 * 1024  # 64 MiB control ceiling


class ServiceError(RuntimeError):
    """Base error returned by simoptica_service."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


class ProtocolVersionError(ServiceError):
    """Raised when client and worker disagree on PROTOCOL_VERSION."""


class LeaseMismatchError(ServiceError):
    """Raised when a request presents a missing, expired, or fenced session_lease."""


class ServiceTimeoutError(ServiceError, TimeoutError):
    """Raised when an RPC or GPU wait exceeds its timeout."""


class PartialFrameTimeoutError(ServiceTimeoutError):
    """Raised when a socket times out mid-frame after consuming >= 1 byte."""


class WorkerCrashedError(ServiceError):
    """Raised when the worker subprocess exits unexpectedly."""


def raise_for_error(resp: dict[str, Any]) -> None:
    if resp.get("ok", False):
        return
    code = str(resp.get("error_code", "INTERNAL_ERROR"))
    msg = str(resp.get("error", "Unknown error"))
    if code == "PROTOCOL_VERSION_MISMATCH":
        raise ProtocolVersionError(code, msg)
    if code == "LEASE_MISMATCH":
        raise LeaseMismatchError(code, msg)
    if code == "TIMEOUT":
        raise ServiceTimeoutError(code, msg)
    raise ServiceError(code, msg)


def send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_FRAME_BYTES:
        raise ServiceError("PAYLOAD_TOO_LARGE", f"Frame size {len(raw)} exceeds limit {MAX_FRAME_BYTES}")
    header = struct.pack("!I", len(raw))
    sock.sendall(header + raw)


def _recv_exact(sock: socket.socket, n: int, *, allow_idle_timeout: bool = False) -> bytes:
    """Read exactly *n* bytes from *sock*.

    When *allow_idle_timeout* is True and a ``socket.timeout`` fires before any
    byte has been received, the raw ``socket.timeout`` is re-raised so idle
    server loops can poll for shutdown. A timeout after >= 1 byte raises
    ``PartialFrameTimeoutError`` so callers close the desynchronized stream.
    """
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except socket.timeout:
            if allow_idle_timeout and len(buf) == 0:
                raise
            raise PartialFrameTimeoutError(
                "TIMEOUT",
                f"Socket timed out mid-frame after {len(buf)}/{n} bytes",
            ) from None
        if not chunk:
            raise EOFError("Connection closed while reading frame")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock: socket.socket) -> dict[str, Any]:
    """Receive one length-prefixed JSON object frame from *sock*."""
    header = _recv_exact(sock, 4, allow_idle_timeout=True)
    (length,) = struct.unpack("!I", header)
    if length == 0 or length > MAX_FRAME_BYTES:
        raise ServiceError("INVALID_FRAME", f"Invalid frame length: {length}")
    raw = _recv_exact(sock, length, allow_idle_timeout=False)
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ServiceError("INVALID_FRAME", "Frame payload must be a JSON object")
    return obj
