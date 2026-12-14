"""
Anti-spoof scoring.

Two modes, chosen automatically:

1. ONNX model (recommended for production) -- if `settings.ANTISPOOF_MODEL_PATH`
   points at an existing file, it's loaded via onnxruntime and used for every
   score() call. Ships pointed at `models/minifasnet_v2_80x80.onnx`, converted
   from the official MiniFASNetV2 checkpoint in the open-source
   "Silent-Face-Anti-Spoofing" project (see scripts/convert_minifasnet_to_onnx.py).

2. Heuristic fallback (zero external downloads) -- FFT moire-pattern energy
   blended with local texture variance (Laplacian). Used automatically when
   no model path is configured or the file can't be loaded. Logged clearly
   so it's obvious which mode is active in production.

Both paths return a float in [0, 1]: higher = more likely a real, live face
rather than a photo/screen replay. That contract is all the rest of the
system depends on, so either implementation is a safe drop-in for the other.
"""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np

import metrics

logger = logging.getLogger("liveness.antispoof")


def _scale_crop(img_bgr: np.ndarray, bbox: tuple[int, int, int, int], scale: float, out_size: int) -> np.ndarray:
    """Reimplements the official Silent-Face-Anti-Spoofing `CropImage.crop`:
    expand the detector's tight face bbox by `scale` around its center,
    clamped to the frame, then resize to a square `out_size`. MiniFASNet is
    trained on this wider, background-inclusive crop -- feeding it a tight
    face-only crop measurably hurts accuracy. `scale` must match the value
    encoded in the model's filename (e.g. 2.7_80x80_MiniFASNetV2.pth -> 2.7).
    """
    src_h, src_w = img_bgr.shape[:2]
    x, y, box_w, box_h = bbox
    scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, scale))
    new_w, new_h = box_w * scale, box_h * scale
    cx, cy = x + box_w / 2, y + box_h / 2
    left, top = cx - new_w / 2, cy - new_h / 2
    right, bottom = cx + new_w / 2, cy + new_h / 2
    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > src_w - 1:
        left -= right - src_w + 1
        right = src_w - 1
    if bottom > src_h - 1:
        top -= bottom - src_h + 1
        bottom = src_h - 1
    crop = img_bgr[int(top) : int(bottom) + 1, int(left) : int(right) + 1]
    return cv2.resize(crop, (out_size, out_size))


class _HeuristicScorer:
    """FFT moire + texture-variance heuristic. No model weights required."""

    def __init__(self, target_size: int = 128):
        self.target_size = target_size

    def _moire_score(self, gray: np.ndarray) -> float:
        f = np.fft.fft2(gray.astype(np.float32))
        fshift = np.fft.fftshift(f)
        magnitude = np.log1p(np.abs(fshift))

        h, w = magnitude.shape
        cy, cx = h // 2, w // 2
        radius = min(h, w) // 6

        y, x = np.ogrid[:h, :w]
        low_freq_mask = (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2

        low_energy = magnitude[low_freq_mask].mean()
        high_energy = magnitude[~low_freq_mask].mean()

        ratio = high_energy / (low_energy + 1e-6)
        return float(np.clip(1.5 - ratio, 0.0, 1.0))

    def _texture_score(self, gray: np.ndarray) -> float:
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        variance = lap.var()
        return float(np.clip(variance / 150.0, 0.0, 1.0))

    def score(self, face_roi_bgr: np.ndarray) -> float:
        if face_roi_bgr is None or face_roi_bgr.size == 0:
            return 0.5

        resized = cv2.resize(face_roi_bgr, (self.target_size, self.target_size))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        moire = self._moire_score(gray)
        texture = self._texture_score(gray)
        combined = 0.6 * moire + 0.4 * texture
        return float(np.clip(combined, 0.0, 1.0))


class _OnnxScorer:
    """Wraps an ONNX classification model.

    `_preprocess`/`_postprocess` below are fitted (and verified against the
    official repo's own labeled sample images) to the official
    Silent-Face-Anti-Spoofing MiniFASNetV1SE/V2 checkpoints -- see
    scripts/convert_minifasnet_to_onnx.py for how models/minifasnet_v2_80x80.onnx
    was produced. Dropping in a *different* ONNX anti-spoof model means
    re-deriving both: input color order/normalization and which output index
    means "real" are not standardized across exports.
    """

    def __init__(self, model_path: str, input_size: int = 80):
        import onnxruntime as ort

        self.input_size = input_size
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        logger.info("Loaded ONNX anti-spoof model from %s", model_path)

    def _preprocess(self, face_roi_bgr: np.ndarray) -> np.ndarray:
        # BGR, NOT normalized to [0,1] -- verified against the official
        # Silent-Face-Anti-Spoofing checkpoints (2.7_80x80_MiniFASNetV2 /
        # 4_0_0_80x80_MiniFASNetV1SE). Their own `to_tensor` has the /255
        # division commented out (src/data_io/functional.py: "return
        # img.float().div(255)  modify by zkx" / "return img.float()"), so
        # the trained weights expect raw 0-255 float input. Feeding [0,1]
        # values (the usual convention) makes the model's output collapse
        # to a near-constant class regardless of input -- confirmed by
        # testing against the repo's own labeled sample images.
        resized = cv2.resize(face_roi_bgr, (self.input_size, self.input_size))
        chw = np.transpose(resized.astype(np.float32), (2, 0, 1))
        return np.expand_dims(chw, axis=0)

    def _postprocess(self, output: np.ndarray) -> float:
        # Softmax, take the "real" class probability. Confirmed against the
        # official repo's own decision code (test.py: `label = argmax(...);
        # if label == 1: real else fake`) -- index 1 is real, 0 and 2 are
        # two different spoof types (print / replay). This mapping is
        # specific to the official MiniFASNetV1SE/V2 3-class checkpoints --
        # re-verify it against any other export before trusting it.
        logits = output.reshape(-1)
        exp = np.exp(logits - np.max(logits))
        probs = exp / exp.sum()
        return float(probs[1]) if probs.shape[0] > 1 else float(probs[0])

    def score(self, face_roi_bgr: np.ndarray) -> float:
        if face_roi_bgr is None or face_roi_bgr.size == 0:
            return 0.5
        inp = self._preprocess(face_roi_bgr)
        outputs = self.session.run(None, {self.input_name: inp})
        return float(np.clip(self._postprocess(outputs[0]), 0.0, 1.0))


class AntiSpoofScorer:
    """Public entry point -- picks ONNX model or heuristic automatically."""

    def __init__(self, model_path: str | None = None, crop_scale: float = 2.7):
        self._impl = None
        self.mode = "heuristic"
        # Only used in onnx mode -- must match the training-time crop scale
        # encoded in the model's filename (2.7 for MiniFASNetV2, 4.0 for
        # MiniFASNetV1SE). Irrelevant for the heuristic fallback.
        self.crop_scale = crop_scale

        if model_path and os.path.isfile(model_path):
            try:
                self._impl = _OnnxScorer(model_path)
                self.mode = "onnx"
            except Exception:
                logger.exception(
                    "Failed to load ONNX anti-spoof model at %s -- falling back to heuristic",
                    model_path,
                )

        if self._impl is None:
            self._impl = _HeuristicScorer()
            logger.warning(
                "Anti-spoof running in HEURISTIC mode (no ONNX model configured/loaded). "
                "Fine for demos; for production accuracy set ANTISPOOF_MODEL_PATH to a "
                "trained model (e.g. MiniFASNet exported to ONNX)."
            )

    def score(self, img_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
        """`img_bgr` is the *full* frame, not a pre-cropped face -- onnx mode
        needs the wider, scale-expanded crop MiniFASNet was trained on, which
        heuristic mode doesn't need, so cropping happens here per-mode
        rather than by the caller."""
        try:
            if self.mode == "onnx":
                crop = _scale_crop(img_bgr, bbox, self.crop_scale, self._impl.input_size)
            else:
                x, y, w, h = bbox
                crop = img_bgr[y : y + h, x : x + w]
            return self._impl.score(crop)
        except Exception:
            metrics.DETECTOR_ERRORS.labels(detector="antispoof").inc()
            logger.exception("Anti-spoof scoring failed on this frame, returning neutral 0.5")
            return 0.5
