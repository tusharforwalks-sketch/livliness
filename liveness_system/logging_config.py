"""Structured logging. In production (LOG_JSON=true) every line is a single
JSON object, so it's directly ingestible by log aggregators (CloudWatch,
Loki, ELK, etc.) without a parsing layer."""

from __future__ import annotations

import json
import logging
import sys
import time

from config import settings


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        # allow callers to pass extra={"session_id": "...", ...}
        for key in ("session_id", "event"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload)


def configure_logging() -> None:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(settings.LOG_LEVEL.upper())

    handler = logging.StreamHandler(sys.stdout)
    if settings.LOG_JSON:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))

    root.addHandler(handler)

    # aiortc/aioice are extremely chatty at INFO -- keep them at WARNING
    # unless the whole app is explicitly running at DEBUG.
    if settings.LOG_LEVEL.upper() != "DEBUG":
        logging.getLogger("aioice").setLevel(logging.WARNING)
        logging.getLogger("aiortc").setLevel(logging.WARNING)
