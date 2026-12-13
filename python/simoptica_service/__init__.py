# SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python resident simoptica_service IPC package for SimOptica."""

from .client import SimOpticaServiceClient
from .protocol import (
    PROTOCOL_VERSION,
    LeaseMismatchError,
    ProtocolVersionError,
    ServiceError,
    ServiceTimeoutError,
    WorkerCrashedError,
)

__all__ = [
    "PROTOCOL_VERSION",
    "LeaseMismatchError",
    "ProtocolVersionError",
    "ServiceError",
    "ServiceTimeoutError",
    "SimOpticaServiceClient",
    "WorkerCrashedError",
]
