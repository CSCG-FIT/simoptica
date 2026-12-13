# Resident Renderer Service (`simoptica_service`)

`python/simoptica_service/` provides a pure-Python **loopback TCP + shared-memory** resident rendering daemon and client. It lets client processes render through a long-lived GPU `simoptica.Renderer` without importing Vulkan/NGX in the client process (and even across different Python versions).

---

## Usage Modes

### 1. Supervised Local Worker (Recommended)

`SimOpticaServiceClient` spawns and manages `python -m simoptica_service.worker` automatically, generating a random 256-bit `auth_token` and supporting automatic crash recovery via `on_reconnect`:

```python
import numpy as np
from simoptica_service import SimOpticaServiceClient

def restore_scene(client: SimOpticaServiceClient) -> None:
    mat_id = client.create_material({"base_color": [0.2, 0.7, 0.4, 1.0], "roughness": 0.4})
    pos = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    mesh_id = client.add_mesh(pos, idx, None, None, mat_id)
    client.add_instance(mesh_id, np.eye(4, dtype=np.float32))
    client.set_lights([{"type": "POINT", "position": [0.2, 0.5, 2.0], "intensity": 20.0}])

with SimOpticaServiceClient(
    backend="simoptica",
    renderer_config={"width": 640, "height": 480, "denoiser": "OFF"},
    shm_slots=2,
    on_reconnect=restore_scene,
) as client:
    restore_scene(client)
    views = [{"camera_id": "cam0", "width": 640, "height": 480, "fx": 500.0, "fy": 500.0,
              "cx": 320.0, "cy": 240.0, "pose_row_major": np.eye(4, dtype=np.float32).tolist()}]
    views[0]["pose_row_major"][2][3] = 2.5

    # Zero-copy shared-memory view (valid ONLY inside the `with` block):
    with client.render_views_shm(views, {"direct_samples": 1, "indirect_samples": 4, "denoiser": "OFF"}) as (frames, meta):
        rgb_copy = frames[0].copy()

    # Or convenience copying wrapper:
    out = client.render_views(views, {"direct_samples": 1, "indirect_samples": 4, "denoiser": "OFF"})
    rgb = out["rgb"][0]
```

### 2. Standalone External Worker

Start a standalone worker (always set `SIMOPTICA_SERVICE_AUTH_TOKEN` in production):

```bash
export SIMOPTICA_SERVICE_AUTH_TOKEN="$(python -c 'import secrets; print(secrets.token_hex(32))')"
PYTHONPATH=_bin/Release:python python -m simoptica_service.worker \
  --host 127.0.0.1 --port 0 --backend simoptica --shm-slots 2
```

The worker prints `READY {"host": "127.0.0.1", "port": <port>, "pid": <pid>}` on stdout. Attach from any Python client using `SimOpticaServiceClient(endpoint={"host": "127.0.0.1", "port": <port>, "auth_token": ...})`.

---

## Lifetime, Reliability & Security Contracts

- **Shared-Memory Lifetime**: NumPy arrays yielded by `render_views_shm()` are direct views into the worker's shared-memory buffer and are valid **only** while inside the `with` block. Call `.copy()` before exiting if you need to retain frames, or call `render_views()`.
- **Crash Recovery (`on_reconnect`)**: If a supervised worker exits unexpectedly and `auto_restart=True`, `SimOpticaServiceClient` restarts the worker and invokes `on_reconnect(client)` to rebuild scene state. If `on_reconnect is None`, post-restart render calls raise `WorkerCrashedError` instead of silently rendering an empty scene.
- **Framing & Partial Timeouts**: Idle connections between frames tolerate socket poll timeouts cleanly; mid-frame partial-header or partial-payload timeouts raise `PartialFrameTimeoutError`, causing the worker to release held SHM slots and close the connection to prevent stream desynchronization.
- **Security Boundary**: `simoptica_service` is intended for **same-host loopback** (`127.0.0.1`) use. Never bind to a public interface without a strong `SIMOPTICA_SERVICE_AUTH_TOKEN` and network isolation (see [SECURITY.md](https://github.com/CSCG-FIT/simoptica/blob/main/SECURITY.md)).
