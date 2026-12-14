# Liveness / Anti-Spoof Detection Service (production)

Real-time "is this a real, moving, live person" check for a WebRTC video
call. Detects: no motion (static photo), no blinking, and screen/photo
replay. Not identity verification — never says *who* someone is, only
whether the feed looks like a live human right now.

## Run it

```bash
docker compose up --build
```

Open **http://localhost:8000**, click **Start Camera + Connect**.
A ready-to-use `.env` ships with sane defaults — edit it before your first
build if you want auth, TURN, or different thresholds.

## What's "production" about it

- **Config via environment** (`config.py`, pydantic-settings) — every
  threshold, CORS origin, session cap, and TTL is an env var with a default.
  Edit `.env`, no code changes needed. See `.env.example` for every option.
- **API-key auth** (optional) — set `API_KEY` in `.env` and every endpoint
  requires it: `X-API-Key` header for plain HTTP, `?api_key=` query param
  for the WebSocket/SSE endpoints (browsers can't set custom headers on
  those). Leave blank to disable for local/dev.
- **Session capacity limit** — `MAX_CONCURRENT_SESSIONS` (default 50);
  `/new_session` returns 503 and new WS connections are rejected past it.
- **Idle-session reaper** — a background task force-closes (and releases
  the aiortc peer connection + face-mesh instance for) any session with no
  activity for `SESSION_TTL_SECONDS` (default 300s), so a dropped client
  (closed tab, dead network) can't leak resources.
- **Graceful shutdown** — FastAPI lifespan hook closes every active peer
  connection cleanly on `SIGTERM`/container stop instead of dropping calls.
- **Structured JSON logs** (`logging_config.py`) — every line is one JSON
  object with a `session_id` where relevant, ready for CloudWatch/Loki/ELK
  without a parsing layer. Noisy `aiortc`/`aioice` internals are dropped to
  WARNING unless `LOG_LEVEL=DEBUG`.
- **`/metrics`** — active session count, verdict breakdown, uptime, plus
  frame-processing throughput/latency, executor queue depth, detector error
  counts, and anti-spoof mode. **`/metrics/prometheus`** exposes the same
  numbers in Prometheus text-exposition format for scraping. `/health` is
  unauthenticated (for container/LB health checks).
- **Debug signals in every SSE event** — `debug.avg_motion_score`,
  `debug.avg_spoof_score`, `debug.latest_ear` plus their thresholds are sent
  alongside every verdict, so you can tune thresholds against your actual
  camera/lighting instead of guessing (this is what exposed the
  `motion_ok=false` false-positive from earlier testing).
- **Pluggable anti-spoof model** (`detectors/antispoof.py`) — set
  `ANTISPOOF_MODEL_PATH` to a MiniFASNet-style ONNX model and it's used
  automatically via `onnxruntime`; unset or missing file falls back to the
  built-in FFT/texture heuristic (logged clearly either way, so it's obvious
  which mode is live). Ships wired up to the official
  [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)
  MiniFASNetV2 model (`models/minifasnet_v2_80x80.onnx`, converted from the
  official `.pth` via `scripts/convert_minifasnet_to_onnx.py`) instead of the
  heuristic. Onnx mode crops a wider, scale-expanded region around the face
  (`ANTISPOOF_CROP_SCALE`, must match the model's filename -- 2.7 for
  MiniFASNetV2, 4.0 for MiniFASNetV1SE) since that's what the model was
  trained on; a tight face-only crop measurably hurts accuracy. Verified
  against the official repo's own labeled real/fake sample images before
  wiring in -- see the preprocessing comments in `detectors/antispoof.py` for
  a non-obvious gotcha (the checkpoint expects raw 0-255 pixel values, not
  the usual [0,1] normalization).
- **TURN server support** — `TURN_URL`/`TURN_USERNAME`/`TURN_CREDENTIAL` in
  `.env`; the server hands ICE config to the client via `/new_session`
  instead of the client hardcoding a public STUN server.
- **Non-root Docker image**, slim base, `HEALTHCHECK`, pinned dependencies,
  resource limits + log rotation in `docker-compose.yml`.
- **Test suite** (`tests/`) covering verdict logic (real/spoof/no_face/
  pending transitions, expiry, single-fire alerts) and each detector module.
  Run with `pytest` inside the container or a local venv.
- Every error path from before is still intact: bad/undecodable frames,
  detector exceptions, WebSocket drops, ICE failures all caught and cleaned
  up without killing the server or other sessions; global exception handler
  returns a clean 500 instead of a stack trace.

## Config reference

See `.env.example` for the full list with comments. Key ones:

| Variable | Default | What it does |
|---|---|---|
| `API_KEY` | (blank) | If set, all endpoints require it |
| `MAX_CONCURRENT_SESSIONS` | 50 | Hard cap on simultaneous calls |
| `SESSION_TTL_SECONDS` | 300 | Idle session auto-cleanup |
| `TURN_URL` / `TURN_USERNAME` / `TURN_CREDENTIAL` | (blank) | For clients behind restrictive NATs |
| `MOTION_PIXEL_DELTA_THRESHOLD` | 4.0 | Lower = more sensitive to motion |
| `MOTION_MIN_RATIO` | 0.10 | Fraction of the motion window that must show motion |
| `MOTION_WINDOW_SECONDS` / `EAR_WINDOW_SECONDS` / `SPOOF_WINDOW_SECONDS` | 6.0 / 12.0 / 8.0 | Rolling window length in seconds (not frame count), so behavior is consistent regardless of client framerate |
| `SPOOF_REAL_THRESHOLD` | 0.6 | Anti-spoof score cutoff |
| `ANTISPOOF_MODEL_PATH` | (blank) | Path to ONNX model; blank = heuristic fallback |
| `ANTISPOOF_CROP_SCALE` | 2.7 | Onnx-mode crop scale; must match the model filename (2.7 = MiniFASNetV2, 4.0 = MiniFASNetV1SE) |
| `DETECT_EVERY_N_FRAMES` | 2 | Run face-mesh/motion on every Nth raw frame; main lever for concurrent-session capacity |
| `FRAME_MAX_WIDTH` | 480 | Downscale frames to at most this width before detection; 0 disables |
| `DETECTOR_THREAD_WORKERS` | 4 | Shared thread pool size for CPU-bound detector work -- size this against real CPU cores, not against `MAX_CONCURRENT_SESSIONS` (see Scaling notes) |

## Verdict logic (unchanged from the prototype, now tunable)

Three rolling signals, all must pass for `"real"`:

1. **Motion** — frame-differencing scoped to the face bounding box.
2. **Blink** — Eye Aspect Ratio dipping below threshold and recovering.
3. **Anti-spoof score** — ONNX model or FFT/texture heuristic.

`session.py`'s `LivenessSession.evaluate()` combines these into `pending`,
`real`, `spoof_suspected`, or `no_face`. An SSE `verdict_change` event fires
only when the verdict flips; `heartbeat` events fire every
`HEARTBEAT_INTERVAL_SECONDS` regardless, carrying the same debug block.

## Scaling notes

The session store and aiortc peer connections are process-local (in-memory
dict), so `uvicorn --workers N > 1` would split sessions across processes
that can't see each other — don't do that. Instead scale **horizontally**:
run multiple containers behind a load balancer with **sticky sessions**
(route by `session_id`, since a WebRTC call must stay pinned to the process
that holds its `RTCPeerConnection`).

**`MAX_CONCURRENT_SESSIONS` and `DETECTOR_THREAD_WORKERS` must agree with
each other and with the container's CPU allocation.** Every concurrent
session pumps frames through the same shared thread pool
(`DETECTOR_THREAD_WORKERS`, default 4) running MediaPipe face-mesh + OpenCV
+ FFT/ONNX per frame — genuinely CPU-bound work. A high session cap on a
small worker pool doesn't reject excess load, it just makes every session's
frames queue and verdicts lag further and further behind real time, which
is worse than an honest 503. The server logs a startup warning if
`MAX_CONCURRENT_SESSIONS` looks high relative to `DETECTOR_THREAD_WORKERS`.
As a starting point, size `DETECTOR_THREAD_WORKERS` close to the number of
CPU cores available to the container, and use `DETECT_EVERY_N_FRAMES` /
`FRAME_MAX_WIDTH` to cut the per-frame cost so the pool goes further before
raising the CPU allocation. Watch `executor_queue_depth` and
`frame_processing_seconds` on `/metrics` to tell whether the pool is
keeping up.

## Files

```
server.py              FastAPI app, WS signaling, SSE alerts, CORS, auth, metrics
webrtc_handler.py       aiortc peer connection + async frame pipeline
session.py              Time-windowed rolling state machine + verdict logic
config.py               Centralized env-var settings
metrics.py               Prometheus counters/histograms/gauges + JSON snapshot
logging_config.py        Structured JSON logging setup
detectors/
  motion.py             Frame-differencing motion detector (face-ROI scoped)
  face_liveness.py       MediaPipe face mesh + EAR/blink computation
  antispoof.py            ONNX model (optional) + FFT/texture heuristic fallback
static/index.html       Plain HTML/JS test client (webcam, WS signaling, SSE log)
tests/                  pytest unit tests for session + detector logic
models/
  minifasnet_v2_80x80.onnx     Converted anti-spoof model (see below)
  pretrained_source/           Official .pth checkpoints the onnx was converted from
scripts/
  convert_minifasnet_to_onnx.py  One-time .pth -> .onnx conversion (needs torch+onnx, not a runtime dep)
  minifasnet_src/MiniFASNet.py   Vendored model definition (Apache-2.0), needed only by the conversion script
Dockerfile              Non-root, healthcheck, pinned deps
docker-compose.yml       Resource limits, log rotation, env_file
.env / .env.example     Runtime configuration
requirements.txt
```
