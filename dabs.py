"""
dabs.py - Pure dab-detection logic.

No camera, no MediaPipe, no OpenCV imports here.  Everything works on plain
(x, y) points in normalised image coordinates (0..1, y grows *downwards*,
as produced by most pose landmarker models), so the whole module can be
unit-tested with synthetic poses.

Concepts
--------
* A *full dab*: one arm snaps straight out, diagonally upward, while the
  other arm folds across the face.  A looser fallback shape (one wrist
  clearly up and out, the other up at the face, elbow angles ignored)
  also counts, because webcam pose tracking of a fast dab is imperfect.
* A *half dab*: both arms swipe fast to the same side (left or right).
  If the swipe ends in a full-dab pose, a full dab is counted instead.
* Speeds are measured *relative to the shoulders*, in shoulder-widths per
  second.  Walking towards the camera or leaning therefore does not, by
  itself, look like a fast wrist.
* A counted full dab must be "re-armed": the pose has to be left briefly
  before the next full dab can count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

# --------------------------------------------------------------------------
# Basic geometry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    z: float = 0.0

    def __sub__(self, other: "Point") -> "Point":
        return Point(self.x - other.x, self.y - other.y, self.z - other.z)

    def __add__(self, other: "Point") -> "Point":
        return Point(self.x + other.x, self.y + other.y, self.z + other.z)

    def distance_to(self, other: "Point") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


@dataclass(frozen=True)
class Pose:
    """The landmarks the detector needs. ``nose`` is optional."""

    left_shoulder: Point
    right_shoulder: Point
    left_elbow: Point
    right_elbow: Point
    left_wrist: Point
    right_wrist: Point
    nose: Optional[Point] = None

    @property
    def shoulder_centre(self) -> Point:
        return Point(
            (self.left_shoulder.x + self.right_shoulder.x) / 2.0,
            (self.left_shoulder.y + self.right_shoulder.y) / 2.0,
        )

    @property
    def shoulder_width(self) -> float:
        return self.left_shoulder.distance_to(self.right_shoulder)

    @property
    def face_point(self) -> Point:
        """Where the face is; estimated from the shoulders if unknown."""
        if self.nose is not None:
            return self.nose
        centre = self.shoulder_centre
        return Point(centre.x, centre.y - 0.6 * max(self.shoulder_width, 1e-6))


def _angle_at(vertex: Point, a: Point, b: Point) -> float:
    """Angle (degrees) at ``vertex`` between the rays to ``a`` and ``b``."""
    v1 = a - vertex
    v2 = b - vertex
    n1 = math.hypot(v1.x, v1.y)
    n2 = math.hypot(v2.x, v2.y)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cosang = (v1.x * v2.x + v1.y * v2.y) / (n1 * n2)
    cosang = max(-1.0, min(1.0, cosang))
    return math.degrees(math.acos(cosang))


# --------------------------------------------------------------------------
# Single-frame pose rules
# --------------------------------------------------------------------------

# Tuning constants (in shoulder-width units unless noted).
# Deliberately forgiving: a real dab in a real room, tracked by a laptop
# webcam, rarely produces textbook geometry.  The speed check (and the
# requirement that the *other* wrist be up at the face) is what stops
# ordinary arm movements from counting.
STRAIGHT_ELBOW_MIN_DEG = 120.0   # elbow angle for an arm to count as straight
STRAIGHT_RISE_MIN = 0.25         # wrist must be this far above the shoulder
STRAIGHT_REACH_MIN = 0.25        # ... and this far out to the side
DIAGONAL_MIN_DEG = 5.0           # diagonal-up angle above the horizontal
DIAGONAL_MAX_DEG = 85.0
FOLDED_FACE_MAX_DIST = 1.30      # folded wrist within this of the face point
FOLDED_ELBOW_DROP_MIN = 0.0      # folded elbow at/below its shoulder (no real drop needed)
# Fallback shape (elbow angle ignored): one wrist clearly up and out while
# the other wrist is up at the face.  Catches dabs where the pose model
# bends the 'straight' elbow or loses the folded arm's exact shape.
FALLBACK_RISE_MIN = 0.35
FALLBACK_REACH_MIN = 0.30


def _arm_is_straight_and_up(pose: Pose, side: str) -> bool:
    if side == "left":
        shoulder, elbow, wrist = pose.left_shoulder, pose.left_elbow, pose.left_wrist
        outward_sign = 1.0 if pose.left_shoulder.x >= pose.shoulder_centre.x else -1.0
        # A person's left shoulder sits on the right of the image when they
        # face the camera, and on the left in a mirrored/selfie view.  Using
        # the shoulder's own offset from the centre works for both.
    else:
        shoulder, elbow, wrist = pose.right_shoulder, pose.right_elbow, pose.right_wrist
        outward_sign = 1.0 if pose.right_shoulder.x >= pose.shoulder_centre.x else -1.0

    sw = pose.shoulder_width
    if sw < 1e-6:
        return False

    if _angle_at(elbow, shoulder, wrist) < STRAIGHT_ELBOW_MIN_DEG:
        return False

    dx = (wrist.x - shoulder.x) * outward_sign  # positive = outwards
    dy_up = shoulder.y - wrist.y                 # positive = upwards (y is down)
    if dy_up < STRAIGHT_RISE_MIN * sw:
        return False
    if dx < STRAIGHT_REACH_MIN * sw:
        return False

    angle = math.degrees(math.atan2(dy_up, dx))
    return DIAGONAL_MIN_DEG <= angle <= DIAGONAL_MAX_DEG


def _arm_is_folded_across_face(pose: Pose, side: str) -> bool:
    if side == "left":
        shoulder, elbow, wrist = pose.left_shoulder, pose.left_elbow, pose.left_wrist
    else:
        shoulder, elbow, wrist = pose.right_shoulder, pose.right_elbow, pose.right_wrist

    sw = pose.shoulder_width
    if sw < 1e-6:
        return False

    # Wrist ends up close to the face ...
    if wrist.distance_to(pose.face_point) > FOLDED_FACE_MAX_DIST * sw:
        return False
    # ... having crossed towards / over the body's midline ...
    centre_x = pose.shoulder_centre.x
    crossed = (shoulder.x - centre_x) * (wrist.x - centre_x) <= 0.25 * sw * sw
    if not crossed and abs(wrist.x - centre_x) > 0.35 * sw:
        return False
    # ... while the elbow drops down (the classic folded-arm shape).
    if elbow.y - shoulder.y < FOLDED_ELBOW_DROP_MIN * sw:
        return False
    return True


def _arm_is_raised_and_out(pose: Pose, side: str) -> bool:
    """Fallback 'straight arm': wrist clearly above shoulder level and out
    to its own side.  Elbow angle is ignored - webcam pose models often
    bend a genuinely straight arm, especially at the edge of the frame."""
    if side == "left":
        shoulder, wrist = pose.left_shoulder, pose.left_wrist
        outward_sign = 1.0 if pose.left_shoulder.x >= pose.shoulder_centre.x else -1.0
    else:
        shoulder, wrist = pose.right_shoulder, pose.right_wrist
        outward_sign = 1.0 if pose.right_shoulder.x >= pose.shoulder_centre.x else -1.0
    sw = pose.shoulder_width
    if sw < 1e-6:
        return False
    dx = (wrist.x - shoulder.x) * outward_sign
    dy_up = shoulder.y - wrist.y
    return dy_up >= FALLBACK_RISE_MIN * sw and dx >= FALLBACK_REACH_MIN * sw


def _wrist_near_face(pose: Pose, side: str) -> bool:
    """Fallback 'folded arm': wrist simply up near the face point."""
    wrist = pose.left_wrist if side == "left" else pose.right_wrist
    sw = pose.shoulder_width
    if sw < 1e-6:
        return False
    return wrist.distance_to(pose.face_point) <= FOLDED_FACE_MAX_DIST * sw


def full_dab_side(pose: Pose) -> Optional[str]:
    """
    Return ``"left"`` or ``"right"`` if ``pose`` is a full dab, else None.

    The returned side is the side of the *straight* arm (the person's own
    left/right, as labelled by the pose model).

    Two shapes count: the primary shape (straight diagonal arm + arm
    folded across the face) and a looser fallback (one wrist clearly up
    and out + the other wrist up at the face, elbow angles ignored).
    Both require the non-raised wrist to be at the face, so waving with
    one hand while the other arm hangs down never counts.
    """
    if _arm_is_straight_and_up(pose, "left") and _arm_is_folded_across_face(pose, "right"):
        return "left"
    if _arm_is_straight_and_up(pose, "right") and _arm_is_folded_across_face(pose, "left"):
        return "right"
    # Fallback shape.
    if _arm_is_raised_and_out(pose, "left") and _wrist_near_face(pose, "right"):
        return "left"
    if _arm_is_raised_and_out(pose, "right") and _wrist_near_face(pose, "left"):
        return "right"
    return None


def is_full_dab(pose: Pose) -> bool:
    return full_dab_side(pose) is not None


def dab_diagnostics(pose: Pose) -> dict:
    """Per-condition pass/fail for a pose, for on-screen self-diagnosis.

    ``straight``/``folded`` reflect both the primary and fallback shapes,
    so a Y means that side satisfies its half of *some* counting shape.
    """
    straight = {
        side: _arm_is_straight_and_up(pose, side) or _arm_is_raised_and_out(pose, side)
        for side in ("left", "right")
    }
    folded = {
        side: _arm_is_folded_across_face(pose, side) or _wrist_near_face(pose, side)
        for side in ("left", "right")
    }
    side = full_dab_side(pose)
    def yn(b):
        return "Y" if b else "N"
    summary = (
        f"straight L:{yn(straight['left'])} R:{yn(straight['right'])}  "
        f"folded L:{yn(folded['left'])} R:{yn(folded['right'])}  "
        f"pose:{side or '-'}"
    )
    return {
        "straight_left": straight["left"],
        "straight_right": straight["right"],
        "folded_left": folded["left"],
        "folded_right": folded["right"],
        "pose_side": side,
        "summary": summary,
    }


# --------------------------------------------------------------------------
# Speed + stateful tracking
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DabEvent:
    kind: str        # "full" or "half"
    side: str        # full: straight-arm side; half: "left"/"right" swipe direction (image space)
    speed: float     # shoulder-widths / second that triggered the event
    timestamp: float


@dataclass
class _PrevFrame:
    t: float
    left_rel: Point
    right_rel: Point


def _relative(wrist: Point, pose: Pose) -> Point:
    """Wrist position relative to the shoulder centre, in shoulder widths."""
    sw = max(pose.shoulder_width, 1e-6)
    centre = pose.shoulder_centre
    return Point((wrist.x - centre.x) / sw, (wrist.y - centre.y) / sw)


@dataclass
class DabTracker:
    """
    Feed it one Pose per frame (with a monotonic timestamp in seconds).

    ``update()`` returns the list of events triggered by that frame
    (usually empty).  ``too_slow`` is True while a correct full-dab pose
    is being held that was entered too slowly.  ``left_speed`` /
    ``right_speed`` expose the latest wrist speeds for a UI meter.
    """

    min_speed: float = 2.0        # full dab, shoulder-widths / sec
    half_min_speed: float = 1.4   # half dab, shoulder-widths / sec
    half_min_distance: float = 1.0 / 3.0  # per wrist, in shoulder widths
    rearm_time: float = 0.15      # seconds out of pose before re-arming
    sweep_window: float = 0.6     # seconds a half-dab sweep may take
    peak_window: float = 0.45     # seconds of wrist-speed history judged on pose entry

    full_count: int = 0
    half_count: int = 0
    too_slow: bool = False
    left_speed: float = 0.0
    right_speed: float = 0.0
    left_peak_speed: float = 0.0
    right_peak_speed: float = 0.0

    _prev: Optional[_PrevFrame] = field(default=None, repr=False)
    _armed: bool = field(default=True, repr=False)
    _out_of_pose_since: Optional[float] = field(default=None, repr=False)
    _in_pose: bool = field(default=False, repr=False)
    # Half-dab sweep baseline: where both wrists started, and when.
    _sweep_start: Optional[_PrevFrame] = field(default=None, repr=False)
    _last_full_at: Optional[float] = field(default=None, repr=False)
    _speed_history: list = field(default_factory=list, repr=False)

    # -- internal helpers ---------------------------------------------------

    def _speeds(self, pose: Pose, t: float) -> tuple[float, float]:
        left_rel = _relative(pose.left_wrist, pose)
        right_rel = _relative(pose.right_wrist, pose)
        if self._prev is None or t <= self._prev.t:
            self._prev = _PrevFrame(t, left_rel, right_rel)
            return 0.0, 0.0
        dt = t - self._prev.t
        ls = left_rel.distance_to(self._prev.left_rel) / dt
        rs = right_rel.distance_to(self._prev.right_rel) / dt
        self._prev = _PrevFrame(t, left_rel, right_rel)
        return ls, rs

    def _check_half_dab(self, pose: Pose, t: float) -> Optional[DabEvent]:
        left_rel = _relative(pose.left_wrist, pose)
        right_rel = _relative(pose.right_wrist, pose)

        if self._sweep_start is None:
            self._sweep_start = _PrevFrame(t, left_rel, right_rel)
            return None

        start = self._sweep_start
        elapsed = t - start.t
        if elapsed <= 0:
            return None
        if elapsed > self.sweep_window:
            # Too old to count as one swipe; start again from here.
            self._sweep_start = _PrevFrame(t, left_rel, right_rel)
            return None

        dx_left = left_rel.x - start.left_rel.x
        dx_right = right_rel.x - start.right_rel.x
        dy_left = left_rel.y - start.left_rel.y
        dy_right = right_rel.y - start.right_rel.y

        # Both wrists must travel the same horizontal way, far enough,
        # mostly horizontally (dropping the arms is mostly vertical).
        same_direction = dx_left * dx_right > 0
        far_enough = (
            abs(dx_left) >= self.half_min_distance
            and abs(dx_right) >= self.half_min_distance
        )
        mostly_horizontal = (
            abs(dx_left) > 1.2 * abs(dy_left) and abs(dx_right) > 1.2 * abs(dy_right)
        )
        if not (same_direction and far_enough and mostly_horizontal):
            return None

        distance = (abs(dx_left) + abs(dx_right)) / 2.0
        speed = distance / elapsed
        if speed < self.half_min_speed:
            # Keep the baseline: it may still get there inside the window,
            # but if it never reaches the speed it simply times out.
            return None

        direction = "right" if dx_left > 0 else "left"  # image space
        # Re-baseline at the end of the swipe, so swiping straight back
        # is measured fresh and counts again.
        self._sweep_start = _PrevFrame(t, left_rel, right_rel)
        self.half_count += 1
        return DabEvent(kind="half", side=direction, speed=speed, timestamp=t)

    # -- main entry point ---------------------------------------------------

    def update(self, pose: Pose, timestamp: float) -> list[DabEvent]:
        events: list[DabEvent] = []
        self.left_speed, self.right_speed = self._speeds(pose, timestamp)
        # Peak wrist speed over the recent window: by the frame the pose
        # becomes valid the wrist has usually arrived and decelerated, so
        # judging that single frame reads real snaps as 'too slow'.
        self._speed_history.append((timestamp, self.left_speed, self.right_speed))
        cutoff = timestamp - self.peak_window
        self._speed_history = [h for h in self._speed_history if h[0] >= cutoff]
        self.left_peak_speed = max((h[1] for h in self._speed_history), default=0.0)
        self.right_peak_speed = max((h[2] for h in self._speed_history), default=0.0)

        side = full_dab_side(pose)
        in_pose = side is not None

        # Re-arming: only after leaving the pose for a short while.
        if not in_pose:
            if self._out_of_pose_since is None:
                self._out_of_pose_since = timestamp
            elif timestamp - self._out_of_pose_since >= self.rearm_time:
                self._armed = True
                self.too_slow = False
        else:
            self._out_of_pose_since = None

        if in_pose and not self._in_pose:
            # Edge: the pose has just been entered.  Judge the snap by the
            # straight arm's PEAK wrist speed over the recent window, not
            # the (already decelerated) speed on this exact frame.
            assert side is not None
            snap_speed = self.left_peak_speed if side == "left" else self.right_peak_speed
            if self._armed:
                if snap_speed >= self.min_speed:
                    events.append(
                        DabEvent(kind="full", side=side, speed=snap_speed, timestamp=timestamp)
                    )
                    self.full_count += 1
                    self._armed = False
                    self.too_slow = False
                    self._last_full_at = timestamp
                    # A full dab consumes any sweep in progress.
                    self._sweep_start = None
                else:
                    self.too_slow = True
            self._in_pose = True
            # A frame that is a full-dab pose never also counts as a half
            # dab: if the pose was reached fast, the full dab above is the
            # count; if it was reached slowly, nothing counts.
            return events

        if in_pose:
            self._in_pose = True
            return events

        self._in_pose = False
        self.too_slow = False

        # Half dab (only considered when not in a full-dab pose).
        half = self._check_half_dab(pose, timestamp)
        if half is not None:
            events.append(half)

        return events
