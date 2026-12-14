"""
Centralized configuration. Everything tunable is an environment variable
with a sane default, so the same image can be promoted from dev -> staging
-> prod without code changes.

Load order (pydantic-settings default): real environment variables, then
a `.env` file in the working directory if present.
"""

from __future__ import annotations

from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ---- app / networking -------------------------------------------------
    APP_ENV: str = "production"
    LOG_LEVEL: str = "INFO"
    LOG_JSON: bool = True

    # Comma-separated list, e.g. "https://app.example.com,https://admin.example.com"
    CORS_ORIGINS: str = "*"

    # If set, /new_session, /health and /metrics require header `X-API-Key`.
    # /ws/signal and /alerts (browser WebSocket/EventSource can't set custom
    # headers) accept it as a `?api_key=` query param instead.
    API_KEY: Optional[str] = None

    MAX_CONCURRENT_SESSIONS: int = 50

    # A session with no processed frames / no client activity for this long
    # gets force-closed by the background reaper.
    SESSION_TTL_SECONDS: int = 300
    CLEANUP_INTERVAL_SECONDS: int = 30

    # ---- ICE / TURN ---------------------------------------------------------
    STUN_URL: str = "stun:stun.l.google.com:19302"
    TURN_URL: Optional[str] = None
    TURN_USERNAME: Optional[str] = None
    TURN_CREDENTIAL: Optional[str] = None

    # ---- detection tuning ---------------------------------------------------
    # Time-based windows (not frame counts), so behavior is consistent across
    # clients sending video at different framerates.
    MOTION_WINDOW_SECONDS: float = 2.0
    EAR_WINDOW_SECONDS: float = 12.0
    SPOOF_WINDOW_SECONDS: float = 3.0

    MOTION_PIXEL_DELTA_THRESHOLD: float = 4.0
    MOTION_MIN_RATIO: float = 0.10
    # Fixed size the face ROI is resized to before frame-differencing, so
    # per-frame bbox jitter from the face-mesh landmarks can't change the
    # ROI's shape and spuriously reset the motion baseline.
    MOTION_ROI_SIZE: int = 96

    EAR_BLINK_THRESHOLD: float = 0.21
    EAR_MIN_HISTORY_FOR_BLINK: int = 15

    SPOOF_REAL_THRESHOLD: float = 0.6
    # Crop-scale the onnx model expects around the detector's face bbox
    # (background-inclusive, not a tight face-only crop) -- must match the
    # value encoded in the model filename, e.g. 2.7 for
    # 2.7_80x80_MiniFASNetV2.pth, 4.0 for 4_0_0_80x80_MiniFASNetV1SE.pth.
    # Unused in heuristic mode.
    ANTISPOOF_CROP_SCALE: float = 2.7

    NO_FACE_TIMEOUT_SECONDS: float = 8.0
    VERDICT_GRACE_PERIOD_SECONDS: float = 6.0

    ANTISPOOF_EVERY_N_FRAMES: int = 3
    HEARTBEAT_INTERVAL_SECONDS: float = 3.0

    # Path to an ONNX anti-spoof model (e.g. MiniFASNet). If unset or the
    # file doesn't exist, falls back to the built-in FFT/texture heuristic.
    ANTISPOOF_MODEL_PATH: Optional[str] = None

    DETECTOR_THREAD_WORKERS: int = 4

    # ---- per-frame cost controls ---------------------------------------------
    # Run face-mesh/motion detection on only every Nth incoming video frame.
    # Blinks/motion don't need full framerate sampling, and this is the
    # single biggest lever for how many concurrent sessions a given CPU
    # budget can sustain. 1 = process every frame (old behavior).
    DETECT_EVERY_N_FRAMES: int = 2

    # Downscale each frame to at most this width (aspect-preserving) before
    # running any detector. 0 disables downscaling. Face-mesh cost scales
    # with input resolution and liveness detection doesn't need full-res
    # webcam frames.
    FRAME_MAX_WIDTH: int = 480

    @property
    def cors_origin_list(self) -> list[str]:
        if self.CORS_ORIGINS.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def ice_servers(self) -> list[dict]:
        servers = [{"urls": self.STUN_URL}]
        if self.TURN_URL:
            turn_entry = {"urls": self.TURN_URL}
            if self.TURN_USERNAME:
                turn_entry["username"] = self.TURN_USERNAME
            if self.TURN_CREDENTIAL:
                turn_entry["credential"] = self.TURN_CREDENTIAL
            servers.append(turn_entry)
        return servers


settings = Settings()
