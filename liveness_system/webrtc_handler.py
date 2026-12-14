"""
Owns the aiortc RTCPeerConnection lifecycle for one browser call and pumps
incoming video frames through the detection pipeline.

All CPU-bound work (mediapipe, opencv, numpy FFT / ONNX inference) is pushed
onto a shared ThreadPoolExecutor via loop.run_in_executor so the asyncio
event loop -- and therefore every other concurrent call / websocket / SSE
stream -- stays responsive and low-latency.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import cv2

from aiortc import RTCPeerConnection, RTCSessionDescription, RTCConfiguration, RTCIceServer
from aiortc.mediastreams import MediaStreamError

import metrics
from config import settings
from detectors.motion import MotionDetector
from detectors.face_liveness import FaceLivenessDetector
from detectors.antispoof import AntiSpoofScorer
from session import LivenessSession

logger = logging.getLogger("liveness.webrtc")

# Shared pool for CPU-bound detector work across all sessions.
EXECUTOR = ThreadPoolExecutor(
    max_workers=settings.DETECTOR_THREAD_WORKERS, thread_name_prefix="detector"
)


def _downscale(img, max_width: int):
    """Aspect-preserving downscale to at most `max_width`. Face-mesh cost
    scales with input resolution and liveness detection doesn't need
    full-res webcam frames -- this is the cheapest per-frame CPU win."""
    if max_width <= 0:
        return img
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    scale = max_width / w
    return cv2.resize(img, (max_width, max(int(h * scale), 1)))


def _build_ice_servers() -> list[RTCIceServer]:
    servers = [RTCIceServer(urls=settings.STUN_URL)]
    if settings.TURN_URL:
        servers.append(
            RTCIceServer(
                urls=settings.TURN_URL,
                username=settings.TURN_USERNAME or "",
                credential=settings.TURN_CREDENTIAL or "",
            )
        )
    return servers


class CallHandler:
    def __init__(self, session: LivenessSession):
        self.session = session
        self.pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=_build_ice_servers()))
        self._motion = MotionDetector(
            pixel_delta_threshold=settings.MOTION_PIXEL_DELTA_THRESHOLD,
            roi_size=settings.MOTION_ROI_SIZE,
        )
        self._face = FaceLivenessDetector()
        self._antispoof = AntiSpoofScorer(
            model_path=settings.ANTISPOOF_MODEL_PATH, crop_scale=settings.ANTISPOOF_CROP_SCALE
        )
        self._tasks: list[asyncio.Task] = []
        self._closed = False
        self._close_lock = asyncio.Lock()

        metrics.ANTISPOOF_MODE_SESSIONS.labels(mode=self._antispoof.mode).inc()

        @self.pc.on("connectionstatechange")
        async def on_state_change():
            logger.info(
                "peer connection state changed",
                extra={"session_id": self.session.session_id, "event": self.pc.connectionState},
            )
            if self.pc.connectionState in ("failed", "closed", "disconnected"):
                await self.close()

        @self.pc.on("track")
        def on_track(track):
            logger.info(
                "received track", extra={"session_id": self.session.session_id, "event": track.kind}
            )
            if track.kind == "video":
                task = asyncio.ensure_future(self._consume_video(track))
                self._tasks.append(task)

    async def handle_offer(self, sdp: str, type_: str) -> RTCSessionDescription:
        offer = RTCSessionDescription(sdp=sdp, type=type_)
        await self.pc.setRemoteDescription(offer)
        answer = await self.pc.createAnswer()
        await self.pc.setLocalDescription(answer)
        return self.pc.localDescription

    async def _consume_video(self, track) -> None:
        loop = asyncio.get_event_loop()
        frame_count = 0
        processed_count = 0
        heartbeat_task = asyncio.ensure_future(self._heartbeat_loop())
        self._tasks.append(heartbeat_task)

        try:
            while True:
                try:
                    frame = await track.recv()
                except MediaStreamError:
                    logger.info("video track ended", extra={"session_id": self.session.session_id})
                    break

                frame_count += 1
                self.session.frames_processed = frame_count
                self.session.touch()

                # Sample every Nth raw frame for face-mesh/motion -- blinks
                # and motion don't need full-framerate resolution, and this
                # is the main lever for how many concurrent sessions a given
                # CPU budget can sustain.
                if frame_count % settings.DETECT_EVERY_N_FRAMES != 0:
                    metrics.FRAMES_SKIPPED.inc()
                    continue

                try:
                    img = frame.to_ndarray(format="bgr24")
                except Exception:
                    logger.exception(
                        "failed to decode frame", extra={"session_id": self.session.session_id}
                    )
                    continue

                img = _downscale(img, settings.FRAME_MAX_WIDTH)

                processed_count += 1
                run_spoof = (processed_count % settings.ANTISPOOF_EVERY_N_FRAMES) == 0

                start = time.perf_counter()
                try:
                    await loop.run_in_executor(EXECUTOR, self._process_frame_sync, img, run_spoof)
                except Exception:
                    # Never let a single bad frame kill the session.
                    logger.exception(
                        "detector error on frame",
                        extra={"session_id": self.session.session_id, "event": frame_count},
                    )
                    continue
                finally:
                    metrics.FRAME_PROCESSING_SECONDS.observe(time.perf_counter() - start)
                metrics.FRAMES_PROCESSED.inc()

                await self.session.push_alert_if_changed()

        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("video consumer crashed", extra={"session_id": self.session.session_id})
        finally:
            heartbeat_task.cancel()

    def _process_frame_sync(self, img, run_spoof: bool) -> None:
        """Blocking detector work -- runs in the thread pool."""
        try:
            face_result = self._face.process(img)
        except Exception:
            metrics.DETECTOR_ERRORS.labels(detector="face").inc()
            raise

        if not face_result.found:
            self._motion.reset()
            return

        self.session.record_face_seen()
        if face_result.ear is not None:
            self.session.record_ear(face_result.ear)

        x, y, w, h = face_result.bbox
        roi = img[y : y + h, x : x + w]

        try:
            motion_result = self._motion.update(roi)
        except Exception:
            metrics.DETECTOR_ERRORS.labels(detector="motion").inc()
            raise
        self.session.record_motion(motion_result.moved, motion_result.score)

        if run_spoof:
            score = self._antispoof.score(img, face_result.bbox)
            self.session.record_spoof_score(score)

    async def _heartbeat_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(settings.HEARTBEAT_INTERVAL_SECONDS)
                await self.session.push_heartbeat()
        except asyncio.CancelledError:
            pass

    async def close(self) -> None:
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True

        for task in self._tasks:
            task.cancel()
        try:
            await self.pc.close()
        except Exception:
            logger.exception(
                "error closing peer connection", extra={"session_id": self.session.session_id}
            )
        try:
            self._face.close()
        except Exception:
            pass
        metrics.ANTISPOOF_MODE_SESSIONS.labels(mode=self._antispoof.mode).dec()
        self.session.closed = True
