# Architecture

This document describes how SPCT AI CCTV is built today, why it is built that way, and how it will scale from about 10 cameras to 25 and beyond.

- [1. Goals](#1-goals)
- [2. System context](#2-system-context)
- [3. Current design: one process per camera](#3-current-design-one-process-per-camera)
- [4. Processes and threads](#4-processes-and-threads)
- [5. Lifecycle of a camera](#5-lifecycle-of-a-camera)
- [6. Worker pipeline](#6-worker-pipeline)
- [7. Failure handling](#7-failure-handling)
- [8. Capacity analysis](#8-capacity-analysis)
- [9. Target design: shared GPU inference](#9-target-design-shared-gpu-inference)
- [10. Migration plan](#10-migration-plan)
- [11. Design decisions and trade-offs](#11-design-decisions-and-trade-offs)

---

## 1. Goals

| Goal | How it is met |
|---|---|
| Near-real-time alerts | Frames are drained continuously; inference runs on every Nth frame; alerts are sent asynchronously. |
| Dashboard control without redeploys | Realtime database listener reconciles running workers with configuration. |
| Fault isolation | One OS process per camera. |
| No alert spam | Timestamp cooldown plus frame-change comparison. |
| Credential safety | Stream URLs are kept out of logs and payloads. |
| Scale beyond one GPU's per-process memory | Roadmap: one shared inference process (section 9). |

## 2. System context

![System overview](docs/images/system-overview.png)

```mermaid
flowchart LR
    CAM[CCTV / PTZ cameras] -->|RTSP| SRV
    DASH[Web dashboard] -->|settings| DB[(Realtime config DB)]
    DB -->|live listen| SRV[AI inference server]
    SRV -->|HTTPS alert + snapshot| BE[Web backend]
    BE -->|realtime notification| DASH
```

## 3. Current design: one process per camera

![Current architecture](docs/images/architecture-current.png)

```mermaid
flowchart TB
    PM2[PM2] --> P[Parent process: listener and manager]
    P --> L[Config listener thread]
    P --> H[Healthcheck loop every 5 s]
    P --> M[CCTVWorkerManager with lock]
    M -->|spawn| W1[Worker: camera A]
    M -->|spawn| W2[Worker: camera B]
    M -->|spawn| WN[Worker: camera N]
    W1 --> A1[Alert thread]
    W2 --> A2[Alert thread]
    WN --> AN[Alert thread]
```

The parent never imports PyTorch or the model. This keeps its GPU footprint at zero and avoids CUDA-after-fork failures.

## 4. Processes and threads

| Unit | Count | Responsibility |
|---|---|---|
| Parent process | 1 | Configuration listener, worker manager, healthcheck, shutdown. |
| Main thread (parent) | 1 | Sleeps in 5-second steps and calls `restart_dead_workers()`. Handles `KeyboardInterrupt`. |
| Listener thread (parent) | 1 | Created by the database client; runs `handle_snapshot(event)` for each change. |
| Worker process | 1 per enabled camera | Stream reading, inference, filtering, cooldown, snapshot. |
| Alert thread (worker) | 1 per alert, short-lived daemon | HTTP `POST` with a timeout; exceptions are caught and logged. |

### Why processes

- Each worker needs its own CUDA context, and CUDA does not survive `fork`.
- The Python GIL would serialise decoding and post-processing across cameras in a threaded design.
- A crash, hang or memory leak in one stream is contained to one process.

### Why `spawn`

`spawn` starts a fresh interpreter and imports the entry module. Therefore:

1. The worker entry function must be **module-level** so it can be pickled by name.
2. The program entry must be guarded by `if __name__ == "__main__":`, otherwise each child would start its own listener.
3. The model is imported **inside** the worker function, so CUDA is initialised only in the child.

### Who creates what

```python
# main(): once
multiprocessing.set_start_method("spawn", force=True)

# CCTVWorkerManager: whenever a camera must start
proc = multiprocessing.Process(target=run_worker, args=(config,), daemon=True)
proc.start()
```

`set_start_method` only chooses *how* processes are created. The target function and the per-camera config are supplied when each `Process` is built.

## 5. Lifecycle of a camera

```mermaid
stateDiagram-v2
    [*] --> Disabled
    Disabled --> Running: active + AI on + URL + supported service
    Running --> Running: config unchanged and process alive (no action)
    Running --> Restarting: services or URL changed
    Restarting --> Running: new process started
    Running --> Restarting: process died (healthcheck)
    Running --> Disabled: toggled off or deleted
    Disabled --> [*]
```

Reconciliation runs under one lock:

| Desired state vs actual | Action |
|---|---|
| Camera removed or no longer eligible | `terminate()`, `join(5)`, `kill()` as fallback |
| Newly eligible | Start worker |
| Eligible, same config, process alive | None |
| Eligible, config changed | Stop the old worker, start a new one |
| Eligible, process dead | Restart (healthcheck every 5 s) |

**Identity.** Every camera has the key `userId/cameraId`. The manager stores `active_processes[key]` and `active_configs[key]`, so a change to one camera touches only that camera.

**Eligibility.** A camera is eligible only if status is active, AI is enabled, a stream URL exists, and at least one selected service maps to a trained model class.

**Event handling.** The first event carries the whole tree and is parsed directly. Later events carry partial changes, so the handler re-reads the whole camera node to get a consistent view.

## 6. Worker pipeline

```mermaid
flowchart LR
    R[Read frame] --> N{Every Nth frame?}
    N -- no --> R
    N -- yes --> S[Resize 640x640]
    S --> I[Model inference on GPU]
    I --> F[Keep enabled classes only]
    F --> C{Cooldown elapsed and frame changed?}
    C -- no --> R
    C -- yes --> D[Draw boxes, save, Base64]
    D --> T[Alert thread: HTTP POST]
    T --> R
```

Rules that keep the stream live:

- `cap.read()` runs continuously; inference is sampled (for example every 10th frame of a 30 FPS stream is about 3 FPS).
- The cooldown is a **timestamp comparison**, never a `sleep()`, so the buffer does not fall behind real time.
- On a read failure the capture is released, the worker waits a few seconds and reopens it. It never exits.
- Boxes are drawn on the saved snapshot only. The dashboard's live view is the raw stream.

## 7. Failure handling

| Failure | Behaviour |
|---|---|
| Camera offline or transient network loss | Release, wait 3–5 s, reopen; worker stays alive. |
| Worker crashes | Detected within 5 s by the healthcheck; restarted. |
| Backend slow or unreachable | Alert thread times out and logs; frame loop is unaffected. (No retry queue yet.) |
| Configuration deleted | Worker is stopped and joined. |
| Parent stopped by PM2 | `KeyboardInterrupt` closes the listener and stops all workers, avoiding orphaned GPU processes. |

## 8. Capacity analysis

| Resource | Behaviour today | Consequence |
|---|---|---|
| GPU memory | Each worker holds its own CUDA context and model, roughly 0.5–1 GB | 10 cameras ≈ 5–10 GB of a 12 GB card; 25 cameras ≈ 12.5–25 GB, which does not fit. |
| GPU compute | Many small single-image inferences | Poor utilisation; no batching. |
| CPU | Every worker decodes a full-resolution stream | Decode load grows linearly with cameras. |
| Network | One full stream per camera | Sub-streams reduce bandwidth sharply. |
| Database | Full node re-read per change | Fine for tens of cameras. |

Memory per worker is an estimate and should be measured on the target machine with `nvidia-smi` before sizing hardware.

![Roadmap architecture](docs/images/architecture-roadmap.png)

## 9. Target design: shared GPU inference

> Status: **in progress**. This is the plan, not yet in production.

```mermaid
flowchart LR
    C1[Camera 1] --> R1[Reader 1]
    C2[Camera 2] --> R2[Reader 2]
    CN[Camera N] --> RN[Reader N]
    R1 --> Q[(Bounded frame queue)]
    R2 --> Q
    RN --> Q
    Q --> G[Single GPU inference process: batching]
    G --> P[Per-camera filter and cooldown]
    P --> D[Alert dispatcher: async + retry]
    D --> BE[Web backend]
    M[Manager: unchanged] -. starts/stops .-> R1
    M -. starts/stops .-> R2
    M -. starts/stops .-> RN
```

| Component | Role |
|---|---|
| Reader process (per camera) | CPU only. Opens the sub-stream, always keeps the **latest** frame, pushes `(camera_key, timestamp, frame)` to the queue. |
| Frame queue | Bounded, drops the oldest frames when full, so latency stays low instead of growing. Shared memory or a multiprocessing queue. |
| Inference process (1) | Loads the model once, pulls frames from many cameras, runs **batched** inference (FP16 or TensorRT where possible). |
| Post-processing | Per-camera label filter, cooldown and frame-change check, using the camera's configuration. |
| Alert dispatcher | Async HTTP with retry and a small persistent queue; snapshot retention job. |
| Manager | Same reconciliation logic as today, but it starts readers instead of full workers. |

Expected effects:

- GPU memory is nearly independent of camera count (one model copy).
- Batching raises GPU utilisation, so more cameras fit in the same compute budget.
- Readers are cheap and can be distributed across CPU cores.

Risks to watch: the inference process becomes a single point of failure (mitigated by the manager restarting it), and queue backpressure must be tuned so an overloaded GPU drops frames rather than adding delay.

## 10. Migration plan

Ordered so each step is independently useful and reversible.

1. **Measure.** Record VRAM per worker, inference time per frame, CPU per decode, and alert latency with the current 10 cameras.
2. **Quick wins on the current design.** Use sub-streams; tune frame sampling; enable FP16 if accuracy holds.
3. **Alert robustness.** Retry queue, snapshot retention, structured logs.
4. **Reader/inference split behind a flag.** Run the new path for a few cameras beside the old one and compare alerts.
5. **Batching.** Add cross-camera batches and tune batch size against latency.
6. **Cut over** camera by camera, keep the old per-camera worker as a fallback.
7. **Add enforcement and metrics.** Subscription and schedule checks; per-camera FPS, latency and drop counters.

If one GPU is still not enough after step 5, the same manager can shard cameras across several GPUs or servers by key.

## 11. Design decisions and trade-offs

| Decision | Alternative | Why this choice |
|---|---|---|
| Process per camera | Threads in one process | CUDA contexts, GIL, fault isolation. Costs GPU memory per camera. |
| `spawn` | `fork` | Fork after CUDA initialisation breaks child GPU contexts. |
| Realtime listener | Polling | Instant reaction, no wasted reads. |
| Full re-read on partial events | Apply diffs | Simpler and always consistent at this scale. |
| Timestamp cooldown | `sleep` in loop | `sleep` makes the stream buffer fall behind real time. |
| Alerts in daemon threads | Inline `POST` | Network latency must not stall frame reading. |
| Snapshot-only annotation | Annotated live stream | Keeps the live dashboard view cheap and unmodified. |
