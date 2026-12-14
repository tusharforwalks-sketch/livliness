"""
Per-connection liveness session state.

Keeps rolling *time-windowed* buffers of motion / EAR (eye-aspect-ratio) /
anti-spoof scores and derives a verdict. Windows are seconds, not frame
counts, so behavior stays consistent across clients sending video at
different framerates (a slow/stuttering client shouldn't get a
longer-in-wall-clock-time window than a fast one). Owns an asyncio.Queue
that the SSE endpoint drains to push alerts to the browser. All thresholds
come from `config.settings` so behavior can be tuned per-deployment without
code changes.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field

from config import settings
from metrics import VERDICT_TRANSITIONS

# Defensive hard cap so a runaway frame rate can't grow memory unbounded --
# the real bound is framerate * window_seconds, far below this.
_MAX_SAMPLES = 5000


def _prune(dq: deque, window_seconds: float, now: float) -> None:
    while dq and (now - dq[0][0]) > window_seconds:
        dq.popleft()


@dataclass
class LivenessSession:
    session_id: str
    created_at: float = field(default_factory=time.monotonic)
    last_activity_at: float = field(default_factory=time.monotonic)
    alert_queue: "asyncio.Queue[dict]" = field(default_factory=asyncio.Queue)

    # (timestamp, moved, raw_score)
    motion_samples: deque = field(default_factory=lambda: deque(maxlen=_MAX_SAMPLES))
    # (timestamp, ear)
    ear_samples: deque = field(default_factory=lambda: deque(maxlen=_MAX_SAMPLES))
    # (timestamp, score)
    spoof_samples: deque = field(default_factory=lambda: deque(maxlen=_MAX_SAMPLES))

    last_face_seen_at: float = field(default_factory=time.monotonic)
    frames_processed: int = 0
    last_verdict: str = "pending"
    closed: bool = False

    # ---- ingest ----------------------------------------------------------
    def touch(self) -> None:
        self.last_activity_at = time.monotonic()

    def record_motion(self, moved: bool, raw_score: float) -> None:
        now = time.monotonic()
        self.motion_samples.append((now, moved, raw_score))
        _prune(self.motion_samples, settings.MOTION_WINDOW_SECONDS, now)
        self.touch()

    def record_ear(self, ear: float) -> None:
        now = time.monotonic()
        self.ear_samples.append((now, ear))
        _prune(self.ear_samples, settings.EAR_WINDOW_SECONDS, now)
        self.touch()

    def record_spoof_score(self, score: float) -> None:
        now = time.monotonic()
        self.spoof_samples.append((now, score))
        _prune(self.spoof_samples, settings.SPOOF_WINDOW_SECONDS, now)
        self.touch()

    def record_face_seen(self) -> None:
        self.last_face_seen_at = time.monotonic()
        self.touch()

    def is_expired(self) -> bool:
        return (time.monotonic() - self.last_activity_at) > settings.SESSION_TTL_SECONDS

    # ---- derived signals ---------------------------------------------------
    def _motion_ok(self) -> bool:
        now = time.monotonic()
        _prune(self.motion_samples, settings.MOTION_WINDOW_SECONDS, now)
        if len(self.motion_samples) < 10:
            return True  # not enough data yet, don't penalize
        ratio = sum(1 for _, moved, _ in self.motion_samples if moved) / len(self.motion_samples)
        return ratio >= settings.MOTION_MIN_RATIO

    def _blink_detected(self) -> bool:
        now = time.monotonic()
        _prune(self.ear_samples, settings.EAR_WINDOW_SECONDS, now)
        if len(self.ear_samples) < settings.EAR_MIN_HISTORY_FOR_BLINK:
            return True  # not enough data yet, don't penalize
        below = [ear < settings.EAR_BLINK_THRESHOLD for _, ear in self.ear_samples]
        for i in range(1, len(below) - 1):
            if below[i] and not below[i - 1]:
                return True
        return False

    def _spoof_ok(self) -> bool:
        now = time.monotonic()
        _prune(self.spoof_samples, settings.SPOOF_WINDOW_SECONDS, now)
        if not self.spoof_samples:
            return True  # no data yet, don't penalize
        avg = sum(score for _, score in self.spoof_samples) / len(self.spoof_samples)
        return avg >= settings.SPOOF_REAL_THRESHOLD

    def _face_present(self) -> bool:
        return (time.monotonic() - self.last_face_seen_at) < settings.NO_FACE_TIMEOUT_SECONDS

    @staticmethod
    def _verdict_reasons(
        verdict: str, motion_ok: bool, blinked: bool, spoof_ok: bool
    ) -> list[str]:
        """Which specific signal(s) explain this verdict, for alert metadata."""
        if verdict == "no_face":
            return ["no_face_detected"]
        if verdict == "pending":
            return ["grace_period"]
        if verdict == "real":
            return []
        reasons = []
        if not motion_ok:
            reasons.append("no_motion")
        if not blinked:
            reasons.append("no_blink")
        if not spoof_ok:
            reasons.append("low_spoof_score")
        return reasons

    def evaluate(self) -> dict:
        """Compute current verdict + component scores. Does not raise."""
        age = time.monotonic() - self.created_at
        face_present = self._face_present()
        motion_ok = self._motion_ok()
        blinked = self._blink_detected()
        spoof_ok = self._spoof_ok()

        if not face_present:
            verdict = "no_face"
        elif age < settings.VERDICT_GRACE_PERIOD_SECONDS:
            verdict = "pending"
        elif spoof_ok and (motion_ok or blinked):
            # Anti-spoof is the authoritative signal; motion/blink are
            # secondary liveness cues meant to catch a static photo/video
            # replay. Requiring *both* alongside anti-spoof falsely flags a
            # genuinely still, non-blinking real person, so only one is
            # needed once the dedicated anti-spoof check already passes.
            verdict = "real"
        else:
            verdict = "spoof_suspected"

        reasons = self._verdict_reasons(verdict, motion_ok, blinked, spoof_ok)

        avg_motion_score = (
            round(sum(s for _, _, s in self.motion_samples) / len(self.motion_samples), 3)
            if self.motion_samples
            else None
        )
        avg_spoof_score = (
            round(sum(s for _, s in self.spoof_samples) / len(self.spoof_samples), 3)
            if self.spoof_samples
            else None
        )
        latest_ear = round(self.ear_samples[-1][1], 3) if self.ear_samples else None

        return {
            "session_id": self.session_id,
            "verdict": verdict,
            "reasons": reasons,
            "face_present": face_present,
            "motion_ok": motion_ok,
            "blink_detected": blinked,
            "spoof_ok": spoof_ok,
            # raw debug signals -- use these to tune thresholds against your
            # own camera/lighting instead of guessing.
            "debug": {
                "avg_motion_score": avg_motion_score,
                "motion_threshold": settings.MOTION_PIXEL_DELTA_THRESHOLD,
                "avg_spoof_score": avg_spoof_score,
                "spoof_threshold": settings.SPOOF_REAL_THRESHOLD,
                "latest_ear": latest_ear,
                "ear_blink_threshold": settings.EAR_BLINK_THRESHOLD,
            },
            "frames_processed": self.frames_processed,
            "session_age_seconds": round(age, 1),
            "timestamp": time.time(),
        }

    async def push_alert_if_changed(self) -> None:
        result = self.evaluate()
        if result["verdict"] != self.last_verdict:
            self.last_verdict = result["verdict"]
            VERDICT_TRANSITIONS.labels(verdict=result["verdict"]).inc()
            await self.alert_queue.put({**result, "type": "verdict_change"})

    async def push_heartbeat(self) -> None:
        await self.alert_queue.put({**self.evaluate(), "type": "heartbeat"})
