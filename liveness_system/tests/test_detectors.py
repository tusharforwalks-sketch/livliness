import numpy as np

from detectors.motion import MotionDetector
from detectors.antispoof import AntiSpoofScorer
from detectors.face_liveness import FaceLivenessDetector


def test_motion_detector_flags_change_between_frames():
    m = MotionDetector(pixel_delta_threshold=4.0)

    frame1 = np.zeros((100, 100, 3), dtype="uint8")
    frame2 = np.zeros((100, 100, 3), dtype="uint8")
    frame2[:] = 255  # fully different frame -> should register as motion

    first = m.update(frame1)
    assert first.moved is False  # no previous frame yet

    second = m.update(frame2)
    assert second.moved is True
    assert second.score > 4.0


def test_motion_detector_no_motion_on_identical_frames():
    m = MotionDetector(pixel_delta_threshold=4.0)
    frame = (np.random.rand(100, 100, 3) * 255).astype("uint8")

    m.update(frame)
    result = m.update(frame)  # same frame again
    assert result.moved is False
    assert result.score == 0.0


def test_antispoof_scorer_returns_bounded_score():
    scorer = AntiSpoofScorer(model_path=None)  # forces heuristic mode
    assert scorer.mode == "heuristic"

    frame = (np.random.rand(200, 200, 3) * 255).astype("uint8")
    score = scorer.score(frame, (20, 20, 160, 160))
    assert 0.0 <= score <= 1.0


def test_antispoof_scorer_handles_empty_input_gracefully():
    scorer = AntiSpoofScorer(model_path=None)
    score = scorer.score(np.zeros((0, 0, 3), dtype="uint8"), (0, 0, 0, 0))
    assert score == 0.5


def test_face_detector_reports_not_found_on_blank_frame():
    detector = FaceLivenessDetector()
    blank = np.zeros((480, 640, 3), dtype="uint8")
    result = detector.process(blank)
    assert result.found is False
    detector.close()
