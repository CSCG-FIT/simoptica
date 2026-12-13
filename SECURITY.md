# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch and the latest tagged release of SimOptica.

## `simoptica_service` Network & Trust Boundary

The optional resident rendering service (`python/simoptica_service/`) is designed for **same-host inter-process communication** over loopback TCP and POSIX/Windows shared memory (`multiprocessing.shared_memory`):

- **Default bind address**: `127.0.0.1` (`--host 127.0.0.1`).
- **Authentication**:
  - Supervised workers started by `SimOpticaServiceClient` automatically generate a 256-bit random `auth_token` and pass it via `SIMOPTICA_SERVICE_AUTH_TOKEN`.
  - Standalone `python -m simoptica_service.worker` processes **do not require authentication if `SIMOPTICA_SERVICE_AUTH_TOKEN` is unset**.
  - **Do not bind `simoptica_service.worker` to a non-loopback interface (`0.0.0.0` or LAN IP) without setting a strong `SIMOPTICA_SERVICE_AUTH_TOKEN` and network-level isolation**, as RPC messages can load local `.glb` file paths and allocate shared-memory buffers.
- **Endpoint files**: Connection JSON files containing `auth_token` must be kept readable only by the owning user and never committed to source control.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via GitHub Security Advisories on the repository (**Security → Advisories → Report a vulnerability**) rather than opening a public issue. Include reproduction steps, platform/driver versions, and impact assessment.
