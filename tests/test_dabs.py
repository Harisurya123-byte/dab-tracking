"""Camera-free tests for dabs.py. Run with:  python -m pytest tests/ -v"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dabs import DabTracker, Point, Pose, full_dab_side, is_full_dab

# Shoulders are 0.20 apart, centred on (0.50, 0.40). Nose at (0.50, 0.30).
# A person's left side appears on the right of the image (facing camera).

def neutral():
    return Pose(
        left_shoulder=Point(0.60, 0.40), right_shoulder=Point(0.40, 0.40),
        left_elbow=Point(0.65, 0.55), right_elbow=Point(0.35, 0.55),
        left_wrist=Point(0.65, 0.70), right_wrist=Point(0.35, 0.70),
        nose=Point(0.50, 0.30),
    )

def dab_left_straight():
    """Left arm snapped straight up/out, right arm folded across the face."""
    return Pose(
        left_shoulder=Point(0.60, 0.40), right_shoulder=Point(0.40, 0.40),
        left_elbow=Point(0.75, 0.28), right_elbow=Point(0.45, 0.55),
        left_wrist=Point(0.90, 0.16), right_wrist=Point(0.55, 0.30),
        nose=Point(0.50, 0.30),
    )

def dab_right_straight():
    """Mirror image: right arm straight, left arm folded."""
    return Pose(
        left_shoulder=Point(0.60, 0.40), right_shoulder=Point(0.40, 0.40),
        left_elbow=Point(0.55, 0.55), right_elbow=Point(0.25, 0.28),
        left_wrist=Point(0.45, 0.30), right_wrist=Point(0.10, 0.16),
        nose=Point(0.50, 0.30),
    )

def shifted(pose, dx):
    """Same pose with both wrists shifted horizontally by dx (image units)."""
    return Pose(
        left_shoulder=pose.left_shoulder, right_shoulder=pose.right_shoulder,
        left_elbow=pose.left_elbow, right_elbow=pose.right_elbow,
        left_wrist=Point(pose.left_wrist.x + dx, pose.left_wrist.y),
        right_wrist=Point(pose.right_wrist.x + dx, pose.right_wrist.y),
        nose=pose.nose,
    )


# --- single-frame pose rules ------------------------------------------------

def test_full_dab_left_arm_straight():
    assert full_dab_side(dab_left_straight()) == "left"
    assert is_full_dab(dab_left_straight())

def test_full_dab_right_arm_straight():
    assert full_dab_side(dab_right_straight()) == "right"
    assert is_full_dab(dab_right_straight())

def test_neutral_pose_is_not_a_dab():
    assert full_dab_side(neutral()) is None
    assert not is_full_dab(neutral())

# --- full dab counting / speed ----------------------------------------------

def test_fast_full_dab_counts():
    tracker = DabTracker()
    assert tracker.update(neutral(), 0.00) == []
    events = tracker.update(dab_left_straight(), 0.05)  # big move, tiny dt
    assert [e.kind for e in events] == ["full"]
    assert events[0].side == "left"
    assert tracker.full_count == 1

def test_too_slow_dab_does_not_count_and_is_flagged():
    tracker = DabTracker()
    tracker.update(neutral(), 0.0)
    events = tracker.update(dab_left_straight(), 2.0)  # same move, very slow
    assert events == []
    assert tracker.full_count == 0
    assert tracker.too_slow is True

def test_rearm_requirement():
    tracker = DabTracker()
    tracker.update(neutral(), 0.00)
    assert len(tracker.update(dab_left_straight(), 0.05)) == 1
    # Holding the pose does not recount.
    assert tracker.update(dab_left_straight(), 0.10) == []
    # A brief dip out of the pose is not enough to re-arm.
    tracker.update(neutral(), 0.15)
    assert tracker.update(dab_left_straight(), 0.20) == []
    assert tracker.full_count == 1
    # Staying out long enough re-arms, then a fresh fast dab counts again.
    tracker.update(neutral(), 0.25)
    tracker.update(neutral(), 0.45)
    assert len(tracker.update(dab_right_straight(), 0.50)) == 1
    assert tracker.full_count == 2

# --- half dab -----------------------------------------------------------------

def test_half_dab_swipe_right_and_back():
    tracker = DabTracker()
    tracker.update(neutral(), 0.00)
    events = tracker.update(shifted(neutral(), 0.10), 0.15)
    assert [e.kind for e in events] == ["half"]
    assert events[0].side == "right"
    assert tracker.half_count == 1
    # Sweeping straight back counts again, in the other direction.
    events = tracker.update(neutral(), 0.30)
    assert [e.kind for e in events] == ["half"]
    assert events[0].side == "left"
    assert tracker.half_count == 2

def test_slow_swipe_is_not_a_half_dab():
    tracker = DabTracker()
    tracker.update(neutral(), 0.0)
    assert tracker.update(shifted(neutral(), 0.10), 2.0) == []
    assert tracker.half_count == 0

def test_swipe_into_full_dab_counts_full_not_half():
    tracker = DabTracker()
    tracker.update(neutral(), 0.00)
    events = tracker.update(dab_left_straight(), 0.05)
    assert [e.kind for e in events] == ["full"]
    assert tracker.half_count == 0

# --- peak-speed window + forgiving geometry (live-user fixes) ----------------

def test_peak_speed_window_counts_dab_entered_after_deceleration():
    """Wrist snaps fast, arrives, then the pose only becomes valid a few
    frames later at low instantaneous speed. Judging the entry frame alone
    read this as 'too slow'; the peak over the recent window must count it."""
    tracker = DabTracker()
    # Left arm already up near its dab position, right arm still down:
    # not yet a full-dab pose (nothing folded across the face).
    pre_dab = Pose(
        left_shoulder=Point(0.60, 0.40), right_shoulder=Point(0.40, 0.40),
        left_elbow=Point(0.75, 0.28), right_elbow=Point(0.35, 0.55),
        left_wrist=Point(0.88, 0.20), right_wrist=Point(0.35, 0.70),
        nose=Point(0.50, 0.30),
    )
    assert full_dab_side(pre_dab) is None
    tracker.update(neutral(), 0.00)
    tracker.update(pre_dab, 0.05)   # the fast snap happens here
    tracker.update(pre_dab, 0.20)   # wrist has arrived / decelerated
    tracker.update(pre_dab, 0.33)
    # Pose becomes valid only now (folded arm completes it); the straight
    # wrist barely moves on this frame, so instantaneous speed is low...
    events = tracker.update(dab_left_straight(), 0.48)
    assert tracker.left_speed < tracker.min_speed
    # ...but the peak snap speed inside the window still counts the dab.
    assert [e.kind for e in events] == ["full"]
    assert tracker.full_count == 1
    assert tracker.too_slow is False

def test_slightly_bent_straight_arm_still_counts():
    """A real dab's 'straight' arm is rarely locked at 150+ degrees.
    ~140-degree elbow, otherwise a correct fast dab, must count."""
    bent = Pose(
        left_shoulder=Point(0.60, 0.40), right_shoulder=Point(0.40, 0.40),
        left_elbow=Point(0.794, 0.335), right_elbow=Point(0.45, 0.55),
        left_wrist=Point(0.90, 0.16), right_wrist=Point(0.55, 0.30),
        nose=Point(0.50, 0.30),
    )
    assert full_dab_side(bent) == "left"
    tracker = DabTracker()
    tracker.update(neutral(), 0.00)
    events = tracker.update(bent, 0.05)
    assert [e.kind for e in events] == ["full"]
    assert tracker.full_count == 1

# --- v2: fallback shape + still rejecting non-dabs ----------------------------

def test_fallback_shape_counts_when_fast():
    """Elbow tracked as strongly bent (~102 deg, below the 120 deg primary
    rule), but the wrist is clearly up/out and the other wrist is at the
    face. The fallback shape must count this fast dab."""
    fallback = Pose(
        left_shoulder=Point(0.60, 0.40), right_shoulder=Point(0.40, 0.40),
        left_elbow=Point(0.85, 0.40), right_elbow=Point(0.45, 0.55),
        left_wrist=Point(0.90, 0.16), right_wrist=Point(0.55, 0.30),
        nose=Point(0.50, 0.30),
    )
    assert full_dab_side(fallback) == "left"
    tracker = DabTracker()
    tracker.update(neutral(), 0.00)
    events = tracker.update(fallback, 0.05)
    assert [e.kind for e in events] == ["full"]
    assert tracker.full_count == 1

def test_wave_with_other_arm_down_does_not_count():
    """One hand raised high (a wave) with the other arm hanging down:
    the down wrist is far from the face, so neither shape may count it,
    however fast the wave is."""
    wave = Pose(
        left_shoulder=Point(0.60, 0.40), right_shoulder=Point(0.40, 0.40),
        left_elbow=Point(0.75, 0.28), right_elbow=Point(0.35, 0.55),
        left_wrist=Point(0.90, 0.16), right_wrist=Point(0.35, 0.70),
        nose=Point(0.50, 0.30),
    )
    assert full_dab_side(wave) is None
    assert not is_full_dab(wave)
    tracker = DabTracker()
    tracker.update(neutral(), 0.00)
    assert tracker.update(wave, 0.05) == []
    assert tracker.full_count == 0

def test_bent_arm_125_degree_dab_counts():
    """~125-degree elbow on the straight arm (between the old 135 deg rule
    and the new 120 deg rule), otherwise a correct fast dab."""
    bent = Pose(
        left_shoulder=Point(0.60, 0.40), right_shoulder=Point(0.40, 0.40),
        left_elbow=Point(0.813, 0.358), right_elbow=Point(0.45, 0.55),
        left_wrist=Point(0.90, 0.16), right_wrist=Point(0.55, 0.30),
        nose=Point(0.50, 0.30),
    )
    assert full_dab_side(bent) == "left"
    tracker = DabTracker()
    tracker.update(neutral(), 0.00)
    events = tracker.update(bent, 0.05)
    assert [e.kind for e in events] == ["full"]
    assert tracker.full_count == 1
