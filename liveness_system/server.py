"""
FastAPI entrypoint.

- GET      /health                   Liveness check for the server itself.
- GET      /metrics                  Basic JSON operational metrics.
- GET      /new_session              Issue a session id (+ ICE server config).
- WS       /ws/signal/{session_id}   WebRTC signaling (SDP offer -> answer).
- GET      /alerts/{session_id}      Server-Sent Events stream of verdicts.
- /        static/index.html         Plain-JS test client (no CSS/frameworks).

Run with:
    uvicorn server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import metrics
from config import settings
from logging_config import configure_logging
from session import LivenessSession
from webrtc_handler import EXECUTOR, CallHandler

configure_logging()
logger = logging.getLogger("liveness.server")

# session_id -> LivenessSession  (state shared between the websocket and the SSE stream)
SESSIONS: dict[str, LivenessSession] = {}
# session_id -> CallHandler  (owns the aiortc peer connection)
HANDLERS: dict[str, CallHandler] = {}

SESSION_LOCK = asyncio.Lock()

STARTED_AT = time.monotonic()
_reaper_task: asyncio.Task | None = None


async def _reap_expired_sessions() -> None:
    """Background task: force-close sessions that have gone idle past
    SESSION_TTL_SECONDS, so a dropped client (closed tab, lost network)
    can't leak peer connections / threads forever."""
    while True:
        try:
            await asyncio.sleep(settings.CLEANUP_INTERVAL_SECONDS)
            async with SESSION_LOCK:
                expired = [sid for sid, s in SESSIONS.items() if s.is_expired()]
            for sid in expired:
                logger.info("reaping expired session", extra={"session_id": sid})
                await _cleanup_session(sid)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("reaper loop error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _reaper_task
    _reaper_task = asyncio.ensure_future(_reap_expired_sessions())
    logger.info("service starting", extra={"event": f"env={settings.APP_ENV}"})
    if settings.MAX_CONCURRENT_SESSIONS > settings.DETECTOR_THREAD_WORKERS * 8:
        logger.warning(
            "MAX_CONCURRENT_SESSIONS (%s) is high relative to DETECTOR_THREAD_WORKERS (%s) -- "
            "under load, frames will queue behind the shared thread pool and verdicts will lag "
            "behind real time. Raise DETECTOR_THREAD_WORKERS (and the CPU allocation backing it) "
            "or lower MAX_CONCURRENT_SESSIONS so the two numbers actually agree.",
            settings.MAX_CONCURRENT_SESSIONS,
            settings.DETECTOR_THREAD_WORKERS,
        )
    yield
    logger.info("service shutting down, closing all sessions")
    if _reaper_task:
        _reaper_task.cancel()
    async with SESSION_LOCK:
        session_ids = list(HANDLERS.keys())
    for sid in session_ids:
        await _cleanup_session(sid)


app = FastAPI(title="Liveness / Anti-Spoof Detection Service", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- auth -----------------------------------------------------------------
def require_api_key_header(x_api_key: str | None = None) -> None:
    """Dependency for plain HTTP endpoints (can set custom headers)."""
    if settings.API_KEY and x_api_key != settings.API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key header")


def check_api_key_query(api_key: str | None) -> bool:
    """For WS/SSE, browsers can't set custom headers, so accept ?api_key=."""
    if not settings.API_KEY:
        return True
    return api_key == settings.API_KEY


async def api_key_dependency(request: Request) -> None:
    header_key = request.headers.get("x-api-key")
    require_api_key_header(header_key)


# ---- housekeeping -----------------------------------------------------------
async def _get_or_create_session(session_id: str) -> LivenessSession | None:
    """Fetch an existing session, or create one iff under capacity.

    Existence-check and capacity-check happen under one lock acquisition so
    this is the single choke point both the WS signaling endpoint and the
    SSE alerts endpoint go through -- neither can create a session past
    MAX_CONCURRENT_SESSIONS, and two concurrent callers can't both slip
    through a capacity check that was previously a separate, unlocked step.
    Returns None if at capacity and session_id doesn't already exist.
    """
    async with SESSION_LOCK:
        if session_id in SESSIONS:
            return SESSIONS[session_id]
        if len(SESSIONS) >= settings.MAX_CONCURRENT_SESSIONS:
            return None
        SESSIONS[session_id] = LivenessSession(session_id=session_id)
        return SESSIONS[session_id]


async def _cleanup_session(session_id: str) -> None:
    async with SESSION_LOCK:
        handler = HANDLERS.pop(session_id, None)
        SESSIONS.pop(session_id, None)
    if handler is not None:
        try:
            await handler.close()
        except Exception:
            logger.exception("error during session cleanup", extra={"session_id": session_id})


def _sse_format(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


# ---- routes -----------------------------------------------------------------
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "uptime_seconds": round(time.monotonic() - STARTED_AT, 1),
        "active_sessions": len(SESSIONS),
    }


@app.get("/metrics")
async def get_metrics(_: None = Depends(api_key_dependency)):
    async with SESSION_LOCK:
        verdict_counts: dict[str, int] = {}
        for s in SESSIONS.values():
            verdict_counts[s.last_verdict] = verdict_counts.get(s.last_verdict, 0) + 1
        active_sessions = len(SESSIONS)
    metrics.EXECUTOR_QUEUE_DEPTH.set(EXECUTOR._work_queue.qsize())
    return {
        "uptime_seconds": round(time.monotonic() - STARTED_AT, 1),
        "active_sessions": active_sessions,
        "max_concurrent_sessions": settings.MAX_CONCURRENT_SESSIONS,
        "verdict_breakdown": verdict_counts,
        **metrics.snapshot(),
    }


@app.get("/metrics/prometheus")
async def get_metrics_prometheus(_: None = Depends(api_key_dependency)):
    """Prometheus text-exposition format, for scraping (Grafana/Alertmanager
    etc.) instead of polling the plain-JSON /metrics above."""
    metrics.EXECUTOR_QUEUE_DEPTH.set(EXECUTOR._work_queue.qsize())
    body, content_type = metrics.render_prometheus()
    return PlainTextResponse(content=body, media_type=content_type)


@app.get("/new_session")
async def new_session(_: None = Depends(api_key_dependency)):
    async with SESSION_LOCK:
        if len(SESSIONS) >= settings.MAX_CONCURRENT_SESSIONS:
            raise HTTPException(status_code=503, detail="server at max concurrent session capacity")
    return {
        "session_id": str(uuid.uuid4()),
        "ice_servers": settings.ice_servers,
        "heartbeat_interval_seconds": settings.HEARTBEAT_INTERVAL_SECONDS,
    }


@app.websocket("/ws/signal/{session_id}")
async def signal_endpoint(websocket: WebSocket, session_id: str, api_key: str | None = Query(default=None)):
    """
    Minimal non-trickle WebRTC signaling:
      client -> {"type": "offer", "sdp": "..."}
      server -> {"type": "answer", "sdp": "..."}
    Any error is reported back as {"type": "error", "message": "..."} and the
    socket is closed cleanly rather than crashing the server.
    """
    if not check_api_key_query(api_key):
        await websocket.close(code=4401)
        return

    await websocket.accept()

    session = await _get_or_create_session(session_id)
    if session is None:
        await _safe_send(websocket, {"type": "error", "message": "server at max capacity"})
        await websocket.close(code=1013)
        return
    handler: CallHandler | None = None

    try:
        handler = CallHandler(session)
        async with SESSION_LOCK:
            HANDLERS[session_id] = handler

        while True:
            try:
                raw = await websocket.receive_text()
            except WebSocketDisconnect:
                logger.info("websocket disconnected", extra={"session_id": session_id})
                break

            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                await _safe_send(websocket, {"type": "error", "message": "invalid JSON"})
                continue

            msg_type = message.get("type")

            if msg_type == "offer":
                sdp = message.get("sdp")
                if not sdp:
                    await _safe_send(websocket, {"type": "error", "message": "missing sdp"})
                    continue
                try:
                    answer = await handler.handle_offer(sdp, "offer")
                    await _safe_send(websocket, {"type": "answer", "sdp": answer.sdp})
                except Exception as exc:
                    logger.exception("failed to handle offer", extra={"session_id": session_id})
                    await _safe_send(websocket, {"type": "error", "message": f"offer handling failed: {exc}"})

            elif msg_type == "ping":
                await _safe_send(websocket, {"type": "pong"})

            else:
                await _safe_send(websocket, {"type": "error", "message": f"unknown message type: {msg_type}"})

    except Exception:
        logger.exception("signaling loop crashed", extra={"session_id": session_id})
    finally:
        await _cleanup_session(session_id)
        try:
            await websocket.close()
        except Exception:
            pass


async def _safe_send(websocket: WebSocket, payload: dict) -> None:
    try:
        await websocket.send_text(json.dumps(payload))
    except Exception:
        logger.exception("failed to send websocket message")


@app.get("/alerts/{session_id}")
async def alerts_stream(session_id: str, request: Request, api_key: str | None = Query(default=None)):
    """Server-Sent Events stream of liveness verdicts for this session."""
    if not check_api_key_query(api_key):
        raise HTTPException(status_code=401, detail="invalid or missing api_key")

    session = await _get_or_create_session(session_id)
    if session is None:
        raise HTTPException(status_code=503, detail="server at max concurrent session capacity")

    async def event_generator():
        yield _sse_format({"type": "connected", "session_id": session_id})

        try:
            while True:
                if await request.is_disconnected():
                    logger.info("SSE client disconnected", extra={"session_id": session_id})
                    break
                try:
                    event = await asyncio.wait_for(session.alert_queue.get(), timeout=5.0)
                    yield _sse_format(event)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("SSE stream crashed", extra={"session_id": session_id})
            yield _sse_format({"type": "error", "message": "internal error in alert stream"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("unhandled exception", extra={"event": str(request.url)})
    return JSONResponse(status_code=500, content={"error": "internal server error"})


# Serve the plain-JS test client at /
app.mount("/", StaticFiles(directory="static", html=True), name="static")
