# Multi-Camera-CCTV-Surveillance-PPE-Detection-System
# SPCT AI CCTV

**Real-time AI safety monitoring for construction-site CCTV cameras.**
It watches live RTSP/PTZ streams with a YOLOv5 model on an NVIDIA GPU, detects PPE violations such as *No Helmet* and *No Safety Vest*, and sends annotated alerts to a web dashboard within seconds.

![Web dashboard](docs/images/dashboard.png)


---

## Highlights

- **Live detection on RTSP streams**, including PTZ cameras (pan/zoom changes the stream; no PTZ code is needed).
- **Dashboard-driven.** Operators switch cameras and AI services on or off in the web dashboard. The service applies the change in seconds, with no redeploy and no polling.
- **One isolated worker process per camera**, so one failing stream never takes down the others.
- **Alert flood protection.** A time-based cooldown plus a frame-change check keep operators from being spammed.
- **Annotated evidence.** Each alert carries a snapshot with bounding boxes drawn on it.
- **Self-healing.** Dead workers are restarted automatically; camera outages are retried instead of crashing the worker.
- **Credential-safe.** Camera URLs are never logged or sent in alert payloads.

## Current status

| | |
|---|---|
| Production scale today | **About 10 cameras on a single 12 GB GPU** (RTX 4070-class) |
| Detections supported | `No Helmet`, `No Safety Vest` |
| Work in progress | **Scaling to 25+ cameras** with a shared GPU inference process (see [Roadmap](#roadmap)) |

---

## How it works

![System overview](docs/images/system-overview.png)

1. An operator enables a camera and its AI services in the **web dashboard**. The settings are stored in a realtime configuration database.
2. The **listener/manager process** receives the change instantly. For every camera that is switched on, has a stream URL and has at least one supported AI service enabled, it starts a **dedicated worker process**.
3. Each **worker** reads its camera stream, runs the model on every Nth frame on the GPU, and keeps only the detections the operator asked for.
4. When a violation is found and the cooldown has elapsed, the worker draws the boxes on the frame, encodes it, and sends the alert from a background thread so video reading never blocks.
5. The **web backend** stores the alert and pushes a realtime notification to the dashboard.

![Alert detail](docs/images/alert-detail.png)

---

## Multiprocessing model

The service is deliberately built around **processes, not threads**, because every camera needs its own GPU context and its own uninterrupted frame loop.

| Piece | Type | Purpose |
|---|---|---|
| Listener / manager | 1 parent process | Watches configuration, starts, stops and restarts workers. Holds **no GPU memory**. |
| Camera worker | 1 process per enabled camera | RTSP reading, model inference, filtering, cooldown, snapshot. |
| Configuration listener | Thread in the parent | Receives realtime updates from the database. |
| Healthcheck loop | Main thread of the parent | Every 5 s, restarts any worker that exited unexpectedly. |
| Alert sender | Daemon thread inside each worker | Sends the HTTP alert without blocking frame reading. |

Key design decisions:

- **`spawn` start method.** Forking after CUDA is initialised corrupts GPU contexts. With `spawn`, each worker starts as a clean interpreter and loads the model itself.
- **Camera key = `userId/cameraId`.** The manager keeps one process and one configuration per key, so it can restart exactly one camera when its settings change.
- **Lock-protected state.** A single lock guards the process table because the listener thread and the healthcheck thread both touch it.
- **Config comparison.** If a camera's configuration is unchanged and its process is alive, nothing happens. If services or the stream URL change, only that camera restarts.

Details are in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Performance and scaling

| | Today (per-camera model copy) | Target (shared inference) |
|---|---|---|
| GPU memory per camera | Roughly 0.5–1 GB (own CUDA context and model) | Near zero (one shared model) |
| Cameras on a 12 GB GPU | ~10 in production | 25+ |
| Process layout | 1 full worker per camera | Lightweight readers plus 1 inference process |

Ten cameras at roughly 0.5–1 GB each already use around 5–10 GB of a 12 GB card, so simply adding workers will not reach 25 cameras. The roadmap removes that limit instead of buying a bigger GPU.

![Current architecture](docs/images/architecture-current.png)

---

## Roadmap

![Roadmap architecture](docs/images/architecture-roadmap.png)

- [x] Dashboard-driven camera and service management
- [x] One isolated worker process per camera with auto-restart
- [x] Cooldown and duplicate-frame suppression
- [ ] Use camera sub-streams for inference to cut decode load
- [ ] FP16 / TensorRT optimisation
- [ ] **Shared GPU inference process with cross-camera batching** (25+ cameras)
- [ ] Lightweight RTSP reader processes feeding a bounded frame queue
- [ ] Alert retry queue and snapshot retention cleanup
- [ ] Subscription expiry and per-service schedule enforcement
- [ ] Additional model classes (mask, fire, equipment damage)
- [ ] Metrics endpoint (FPS, latency, alert counts, GPU memory per camera)

---

## Tech stack

| Area | Technology |
|---|---|
| Language | Python 3.11 |
| Detection | YOLOv5 (PyTorch, CUDA) |
| Video | OpenCV with FFmpeg (RTSP) |
| Concurrency | `multiprocessing` (spawn), `threading` |
| Configuration | Firebase Realtime Database (`firebase-admin`) |
| Alerts | HTTPS JSON `POST` to the web backend |
| Supervision | PM2 |
| Hardware | NVIDIA GPU, 12 GB class |

---

## Configuration data model

Each camera is a record under `/db/CCTVs/{userId}/{cameraId}`. The fields below are what the service reads.

| Field | Example | Meaning |
|---|---|---|
| `cctvStatus` | `"Active"` | Camera must be active. |
| `cctvAiEnabled` | `"Active"` | AI must be switched on. |
| `cctvStreamUrl` | `rtsp://…` | Stream to analyse. **Sensitive.** |
| `cctvSubStreamUrl` | `rtsp://…` | Lower-resolution stream. |
| `cctvName`, `cctvLocation`, `cctvSiteName` | `"Cam 01"`, `"Front"` | Shown in alerts. |
| `aiServices` | list of services | Services selected in the dashboard. |

A camera runs only when it is active, AI is enabled, a stream URL exists, and at least one selected service maps to a class the model was trained on.

## Alert payload

```json
{
  "alertTitle": "AI Alert",
  "alertDescription": "No Safety Vest",
  "Img": "<base64 JPEG with boxes>",
  "alertCctvId": "…",
  "alertCctvName": "Cam 01",
  "alertCctvLocation": "Front",
  "alertSiteName": "…",
  "alertAiServiceId": "…",
  "ServicesStr": "No Helmet, No Safety Vest"
}
```

The stream URL is never part of the payload.

---

## Getting started

> Prerequisites: Linux, an NVIDIA GPU with CUDA drivers, Python 3.11, a Firebase project with a service account, and a trained YOLOv5 `best.pt`.

```bash
# 1. Environment
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install opencv-python firebase-admin requests

# 2. Local YOLOv5 code and weights
git clone https://github.com/ultralytics/yolov5
cp /path/to/best.pt .

# 3. Configure: set your service-account path and database URL
#    in the CONFIGURATION block of firebase_updated.py

# 4. Run in the foreground to test
python3 -u firebase_updated.py

# 5. Run under PM2
pm2 start ecosystem.config.js && pm2 save
```

Check which classes your weights contain, then map dashboard names to them in `SERVICE_TO_MODEL_LABEL`:

```bash
python3 -c "import torch; m = torch.hub.load('yolov5','custom','best.pt',source='local'); print(m.names)"
```

---

## Repository layout

```text
firebase_updated.py     listener, camera list parser, worker manager
opencvmodel.py          per-camera worker: RTSP, inference, filtering, alerts
sending.py              async HTTP alert client
compare_frame.py        duplicate-frame suppression
imageconvertbase64.py   snapshot encoding
ecosystem.config.js     PM2 process definition
docs/images/            diagrams and illustrations
ARCHITECTURE.md         detailed design and scaling plan
```

---

## Security

- Never commit service-account keys, camera passwords, or full RTSP URLs.
- Camera URLs are excluded from logs and alert payloads.
- Rotate any camera credential that has ever appeared in logs or source control.

## Known limitations

- The model currently recognises only `No Helmet` and `No Safety Vest`; other dashboard services are ignored with a warning.
- Alerts are best-effort: there is no retry queue yet.
- Subscription expiry and service time windows are not enforced yet.
- Each worker holds its own model copy, which caps a 12 GB GPU at roughly 10 cameras today.
- Saved snapshots need a retention cleanup job.

## License
MIT

## Contact

Add your contact or project link here.
