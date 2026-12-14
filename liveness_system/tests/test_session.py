
import time

from session import LivenessSession


def make_session(session_id="test"):
    return LivenessSession(session_id=session_id)


def test_pending_verdict_during_grace_period():
    s = make_session()
    s.record_face_seen()
    result = s.evaluate()
    assert result["verdict"] == "pending"


def test_no_face_verdict_when_no_face_recently_seen():
    s = make_session()
    s.last_face_seen_at = time.monotonic() - 100  # long ago
    result = s.evaluate()
    assert result["verdict"] == "no_face"


def test_real_verdict_when_all_signals_pass():
    s = make_session()
    s.created_at = time.monotonic() - 10  # past grace period
    s.record_face_seen()

    for _ in range(20):
        s.record_motion(True, 10.0)

    # simulate a blink: EAR dips below threshold then recovers
    for ear in [0.30, 0.30, 0.10, 0.30, 0.30] * 4:
        s.record_ear(ear)

    for _ in range(5):
        s.record_spoof_score(0.9)

    result = s.evaluate()
    assert result["verdict"] == "real"
    assert result["motion_ok"] is True
    assert result["blink_detected"] is True
    assert result["spoof_ok"] is True


def test_spoof_suspected_when_no_motion_and_no_blink():
    # Motion and blink are both secondary cues -- a held-up static photo has
    # neither. Only one of them alongside a good anti-spoof score is enough
    # for "real" (see test_real_verdict_when_still_but_blinked), so this
    # test must fail both to land on spoof_suspected.
    s = make_session()
    s.created_at = time.monotonic() - 10
    s.record_face_seen()

    for _ in range(20):
        s.record_motion(False, 0.5)  # static, e.g. a held-up photo

    for _ in range(18):
        s.record_ear(0.30)  # flat -- no dip, no blink

    for _ in range(5):
        s.record_spoof_score(0.9)

    result = s.evaluate()
    assert result["verdict"] == "spoof_suspected"
    assert result["motion_ok"] is False
    assert result["blink_detected"] is False


def test_real_verdict_when_still_but_blinked():
    # A genuinely still, non-blinking-often real person shouldn't be
    # flagged just for sitting still, as long as anti-spoof is confident
    # and at least one secondary liveness cue (here: a blink) is observed.
    s = make_session()
    s.created_at = time.monotonic() - 10
    s.record_face_seen()

    for _ in range(20):
        s.record_motion(False, 0.5)  # sitting still

    for ear in [0.30, 0.10, 0.30] * 6:
        s.record_ear(ear)  # one blink observed

    for _ in range(5):
        s.record_spoof_score(0.9)

    result = s.evaluate()
    assert result["verdict"] == "real"
    assert result["motion_ok"] is False
    assert result["blink_detected"] is True


def test_spoof_suspected_when_low_antispoof_score():
    s = make_session()
    s.created_at = time.monotonic() - 10
    s.record_face_seen()

    for _ in range(20):
        s.record_motion(True, 10.0)
    for ear in [0.30, 0.10, 0.30] * 6:
        s.record_ear(ear)
    for _ in range(5):
        s.record_spoof_score(0.1)  # looks like a screen/print

    result = s.evaluate()
    assert result["verdict"] == "spoof_suspected"
    assert result["spoof_ok"] is False


def test_verdict_change_alert_only_fires_once():
    import asyncio

    async def run():
        s = make_session()
        s.created_at = time.monotonic() - 10
        s.last_face_seen_at = time.monotonic() - 100  # no_face

        await s.push_alert_if_changed()
        assert s.alert_queue.qsize() == 1

        # same verdict again -- should NOT enqueue a second alert
        await s.push_alert_if_changed()
        assert s.alert_queue.qsize() == 1

    asyncio.run(run())


def test_session_expiry():
    s = make_session()
    assert s.is_expired() is False
    s.last_activity_at = time.monotonic() - 10_000
    assert s.is_expired() is True
