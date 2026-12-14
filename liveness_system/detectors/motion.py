"""Lightweight motion detector, scoped to the face bounding box so a moving
background behind a static photo doesn't falsely count as "alive"."""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np


class MotionResult(NamedTuple):
    moved: bool
    score: float  # raw mean pixel delta, exposed for tuning/debugging


class MotionDetector:
    def __init__(self, pixel_delta_threshold: float, roi_size: int = 96):
        self.pixel_delta_threshold = pixel_delta_threshold
        # The face bbox is recomputed from landmarks every frame and jitters
        # by a few pixels even when the subject is perfectly still, which
        # constantly changed the ROI's shape and reset `_prev_gray` before
        # this fix -- undermining the motion signal on a large fraction of
        # frames. Resizing to a fixed size makes the diff shape-stable.
        self.roi_size = roi_size
        self._prev_gray: np.ndarray | None = None

    def update(self, face_roi_bgr: np.ndarray) -> MotionResult:
        if face_roi_bgr is None or face_roi_bgr.size == 0:
            return MotionResult(False, 0.0)

        resized = cv2.resize(face_roi_bgr, (self.roi_size, self.roi_size))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if self._prev_gray is None:
            self._prev_gray = gray
            return MotionResult(False, 0.0)

        diff = cv2.absdiff(self._prev_gray, gray)
        score = float(np.mean(diff))
        self._prev_gray = gray
        return MotionResult(score > self.pixel_delta_threshold, score)

    def reset(self) -> None:
        self._prev_gray = None
