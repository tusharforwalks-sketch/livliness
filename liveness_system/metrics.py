"""
Prometheus-style metrics for the detection pipeline.

Exposed as plain text at GET /metrics/prometheus (see server.py) for
scraping, and folded into the existing JSON /metrics endpoint via
`snapshot()` so operators without a Prometheus setup still get the same
numbers.
"""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

FRAMES_PROCESSED = Counter(
    "liveness_frames_processed_total",
    "Video frames run through the detector pipeline (face-mesh + motion)",
)
FRAMES_SKIPPED = Counter(
    "liveness_frames_skipped_total",
    "Video frames skipped by DETECT_EVERY_N_FRAMES sampling",
)
DETECTOR_ERRORS = Counter(
    "liveness_detector_errors_total",
    "Exceptions raised while processing a frame, by detector",
    ["detector"],
)
FRAME_PROCESSING_SECONDS = Histogram(
    "liveness_frame_processing_seconds",
    "Wall-clock time spent processing one frame in the detector thread pool",
)
EXECUTOR_QUEUE_DEPTH = Gauge(
    "liveness_executor_queue_depth",
    "Frames waiting for a free detector thread (sampled on /metrics access)",
)
ANTISPOOF_MODE_SESSIONS = Gauge(
    "liveness_antispoof_mode_sessions",
    "Active sessions by anti-spoof mode",
    ["mode"],
)
VERDICT_TRANSITIONS = Counter(
    "liveness_verdict_transitions_total",
    "Verdict change events fired, by resulting verdict",
    ["verdict"],
)


def _gauge_value(gauge: Gauge) -> float:
    return gauge.collect()[0].samples[0].value


def _counter_total(counter: Counter) -> float:
    return sum(s.value for s in counter.collect()[0].samples if s.name.endswith("_total"))


def _by_label(metric, label: str) -> dict:
    out: dict[str, float] = {}
    for sample in metric.collect()[0].samples:
        if label in sample.labels:
            out[sample.labels[label]] = sample.value
    return out


def snapshot() -> dict:
    """Plain-JSON view of the same numbers exposed via /metrics/prometheus."""
    return {
        "frames_processed_total": _counter_total(FRAMES_PROCESSED),
        "frames_skipped_total": _counter_total(FRAMES_SKIPPED),
        "executor_queue_depth": _gauge_value(EXECUTOR_QUEUE_DEPTH),
        "detector_errors": _by_label(DETECTOR_ERRORS, "detector"),
        "antispoof_mode_sessions": _by_label(ANTISPOOF_MODE_SESSIONS, "mode"),
        "verdict_transitions": _by_label(VERDICT_TRANSITIONS, "verdict"),
    }


def render_prometheus() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
