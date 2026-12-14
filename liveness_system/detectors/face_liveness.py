"""Face landmark extraction + Eye Aspect Ratio (blink) computation via
MediaPipe Face Mesh. Runs synchronously/blocking -- caller must offload
to a thread executor to avoid blocking the asyncio event loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import mediapipe as mp
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "mediapipe is required. Install with: pip install mediapipe"
    ) from exc

# Standard 6-point eye landmark subsets for MediaPipe's 468-point face mesh.
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


@dataclass
class FaceResult:
    found: bool
    bbox: tuple[int, int, int, int] | None  # x, y, w, h in pixel coords
    ear: float | None


class FaceLivenessDetector:
    """Not thread-safe for concurrent calls -- use one instance per session
    and always call from the same worker thread (a single session's frames
    are processed sequentially anyway)."""

    def __init__(self):
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    @staticmethod
    def _ear(points: np.ndarray) -> float:
        vertical = np.linalg.norm(points[1] - points[5]) + np.linalg.norm(points[2] - points[4])
        horizontal = np.linalg.norm(points[0] - points[3])
        if horizontal == 0:
            return 0.3  # neutral fallback, avoid div-by-zero spikes
        return float(vertical / (2.0 * horizontal))

    def process(self, frame_bgr: np.ndarray) -> FaceResult:
        h, w = frame_bgr.shape[:2]
        rgb = frame_bgr[:, :, ::-1]
        results = self._mesh.process(rgb)

        if not results.multi_face_landmarks:
            return FaceResult(found=False, bbox=None, ear=None)

        landmarks = results.multi_face_landmarks[0].landmark
        xs = np.array([lm.x * w for lm in landmarks])
        ys = np.array([lm.y * h for lm in landmarks])

        x1, x2 = max(int(xs.min()), 0), min(int(xs.max()), w)
        y1, y2 = max(int(ys.min()), 0), min(int(ys.max()), h)
        bbox = (x1, y1, max(x2 - x1, 1), max(y2 - y1, 1))

        pts = np.stack([xs, ys], axis=1)
        left_ear = self._ear(pts[LEFT_EYE])
        right_ear = self._ear(pts[RIGHT_EYE])
        ear = (left_ear + right_ear) / 2.0

        return FaceResult(found=True, bbox=bbox, ear=ear)

    def close(self) -> None:
        self._mesh.close()
