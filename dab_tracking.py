"""
dab_tracking.py - Dab Tracking (camera app).

Live camera app built on MediaPipe Pose Landmarker + OpenCV:

    python dab_tracking.py [--min-speed 2] [--half-min-speed 1.4]
                           [--camera 0] [--debug]

Press Q or Escape to quit.

The pose/speed rules themselves live in dabs.py (pure logic, unit-tested).
This file only does: model download, camera I/O, drawing, and sound.

The pose model (~9 MB) is downloaded from Google on first run and kept in
the system temp folder - it is never committed to this repo.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:  # pragma: no cover - friendly message for a bare venv
    sys.exit("mediapipe is not installed. Run:  pip install -r requirements.txt")

from dabs import DabEvent, DabTracker, Point, Pose, dab_diagnostics, full_dab_side

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_PATH = os.path.join(tempfile.gettempdir(), "pose_landmarker_lite.task")

# MediaPipe Pose landmark indices used here.
NOSE, L_SHOULDER, R_SHOULDER = 0, 11, 12
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 13, 14, 15, 16

# BGR colours for the HUSS popups - each popup picks the next one.
POPUP_COLOURS = [
    (0, 215, 255), (255, 120, 220), (120, 255, 140),
    (255, 170, 60), (120, 180, 255), (255, 90, 90),
]
GOLD = (0, 215, 255)  # straight arm's hand while a dab is being held (BGR gold-ish)


# --------------------------------------------------------------------------
# Sound: play the next file in sounds/ in order, looping. Best effort only.
# --------------------------------------------------------------------------

class SoundPlayer:
    def __init__(self, folder: str = "sounds"):
        here = os.path.dirname(os.path.abspath(__file__))
        path = folder if os.path.isabs(folder) else os.path.join(here, folder)
        exts = (".wav", ".mp3", ".aiff", ".aif", ".ogg")
        self.files = sorted(
            os.path.join(path, f) for f in os.listdir(path)
            if f.lower().endswith(exts)
        ) if os.path.isdir(path) else []
        self._next = 0

    def play_next(self) -> None:
        if not self.files:
            return
        sound = self.files[self._next % len(self.files)]
        self._next += 1
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["afplay", sound],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif sys.platform.startswith("win"):
                import winsound
                if sound.lower().endswith(".wav"):
                    winsound.PlaySound(sound, winsound.SND_FILENAME | winsound.SND_ASYNC)
                # Non-WAV on Windows: skip silently.
            else:  # Linux etc.: use whatever player happens to exist.
                for player in ("paplay", "aplay", "ffplay"):
                    exe = shutil.which(player)
                    if exe:
                        args = [exe, sound] + (["-nodisp", "-autoexit", "-loglevel", "quiet"]
                                               if player == "ffplay" else [])
                        subprocess.Popen(args, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
                        break
        except Exception:
            pass  # Sound is a bonus; never crash the tracker over it.


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

def ensure_model() -> str:
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 1_000_000:
        print("Downloading pose model (~9 MB, one time only)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def make_landmarker(model_path: str):
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
    )
    return mp_vision.PoseLandmarker.create_from_options(options)


def pose_from_landmarks(lm) -> Pose:
    def pt(i):
        p = lm[i]
        return Point(float(p.x), float(p.y))
    return Pose(
        left_shoulder=pt(L_SHOULDER), right_shoulder=pt(R_SHOULDER),
        left_elbow=pt(L_ELBOW), right_elbow=pt(R_ELBOW),
        left_wrist=pt(L_WRIST), right_wrist=pt(R_WRIST),
        nose=pt(NOSE),
    )


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

@dataclass
class Popup:
    text: str
    x: float          # normalised anchor (the hand that made the move)
    y: float
    born: float
    colour: tuple
    tilt_deg: float
    scale: float

    LIFETIME = 1.8

    def age(self, now: float) -> float:
        return now - self.born


@dataclass
class Overlay:
    popups: list = field(default_factory=list)
    _colour_idx: int = 0

    def add_popup(self, text: str, wrist: Point, now: float,
                  dx: float = 0.0, dy: float = 0.0) -> None:
        colour = POPUP_COLOURS[self._colour_idx % len(POPUP_COLOURS)]
        self._colour_idx += 1
        self.popups.append(Popup(
            text=text, x=wrist.x + dx, y=wrist.y + dy, born=now, colour=colour,
            tilt_deg=random.uniform(-14, 14), scale=random.uniform(1.6, 2.4),
        ))

    def add_huss_pair(self, left_wrist: Point, right_wrist: Point,
                      now: float) -> None:
        """Two HUSS popups per dab, one at each hand. Each call advances
        the colour cycle and randomises tilt/scale, and the second popup
        is nudged slightly so the pair never perfectly overlaps even
        when the wrists land close together (half dab)."""
        self.add_popup("HUSS", left_wrist, now)
        self.add_popup("HUSS", right_wrist, now, dx=0.03, dy=-0.02)

    def draw(self, frame, now: float) -> None:
        h, w = frame.shape[:2]
        self.popups = [p for p in self.popups if p.age(now) < Popup.LIFETIME]
        for p in self.popups:
            t = p.age(now) / Popup.LIFETIME        # 0..1
            cx, cy = int(p.x * w), int((p.y - 0.10 - 0.12 * t) * h)  # floats up
            alpha = max(0.0, 1.0 - t)
            # Tilted text: render on a small patch, rotate it, blend it in.
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(p.text, font, p.scale, 4)
            patch = np.zeros((th + 24, tw + 24, 3), dtype=np.uint8)
            cv2.putText(patch, p.text, (12, th + 8), font, p.scale, p.colour, 4,
                        cv2.LINE_AA)
            centre = (patch.shape[1] / 2, patch.shape[0] / 2)
            rot = cv2.getRotationMatrix2D(centre, p.tilt_deg, 1.0)
            patch = cv2.warpAffine(patch, rot, (patch.shape[1], patch.shape[0]))
            mask = (patch.sum(axis=2) > 0).astype(np.float32) * alpha
            x0, y0 = cx - patch.shape[1] // 2, cy - patch.shape[0] // 2
            # Clip the patch to the frame and blend.
            fx0, fy0 = max(0, x0), max(0, y0)
            fx1, fy1 = min(w, x0 + patch.shape[1]), min(h, y0 + patch.shape[0])
            if fx1 <= fx0 or fy1 <= fy0:
                continue
            px0, py0 = fx0 - x0, fy0 - y0
            roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
            src = patch[py0:py0 + (fy1 - fy0), px0:px0 + (fx1 - fx0)].astype(np.float32)
            m = mask[py0:py0 + (fy1 - fy0), px0:px0 + (fx1 - fx0), None]
            frame[fy0:fy1, fx0:fx1] = (roi * (1 - m) + src * m).astype(np.uint8)


def draw_hand_brackets(frame, pose: Pose, dab_side: str | None) -> None:
    """Corner-bracket box around each hand; gold for a held dab's straight hand."""
    h, w = frame.shape[:2]
    sw_px = pose.shoulder_width * w
    half = max(14, int(0.22 * sw_px))
    arm_len = max(6, half // 2)
    for side, wrist in (("left", pose.left_wrist), ("right", pose.right_wrist)):
        colour = GOLD if (dab_side == side) else (255, 255, 255)
        cx, cy = int(wrist.x * w), int(wrist.y * h)
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            corner = (cx + sx * half, cy + sy * half)
            cv2.line(frame, corner, (corner[0] - sx * arm_len, corner[1]), colour, 2)
            cv2.line(frame, corner, (corner[0], corner[1] - sy * arm_len), colour, 2)


def _px(frame, point: Point) -> tuple:
    h, w = frame.shape[:2]
    return int(point.x * w), int(point.y * h)


def draw_skeleton(frame, pose: Pose) -> None:
    """Dots + connecting lines for the tracked landmarks, always on, so
    the user can see whether tracking actually follows their arms.
    If the dots are not on your hands/elbows, the dab cannot count."""
    lines = [
        (pose.left_shoulder, pose.right_shoulder),
        (pose.left_shoulder, pose.left_elbow),
        (pose.left_elbow, pose.left_wrist),
        (pose.right_shoulder, pose.right_elbow),
        (pose.right_elbow, pose.right_wrist),
    ]
    for a, b in lines:
        cv2.line(frame, _px(frame, a), _px(frame, b), (255, 220, 0), 3, cv2.LINE_AA)
    dots = [
        pose.left_shoulder, pose.right_shoulder,
        pose.left_elbow, pose.right_elbow,
        pose.left_wrist, pose.right_wrist,
    ]
    for point in dots:
        cv2.circle(frame, _px(frame, point), 7, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, _px(frame, point), 7, (0, 0, 0), 1, cv2.LINE_AA)
    if pose.nose is not None:
        cv2.circle(frame, _px(frame, pose.nose), 7, (190, 119, 0), -1, cv2.LINE_AA)  # ocean blue (BGR)
        cv2.circle(frame, _px(frame, pose.nose), 7, (0, 0, 0), 1, cv2.LINE_AA)


def draw_framing_guide(frame) -> None:
    """Guide rectangle inset ~8% from the edges: keep your head and both
    hands inside it, with margin, for the whole dab."""
    h, w = frame.shape[:2]
    x0, y0 = int(w * 0.08), int(h * 0.08)
    x1, y1 = int(w * 0.92), int(h * 0.92)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (120, 255, 120), 2)


def draw_banner(frame, text: str, y: int, colour=(0, 80, 255)) -> None:
    """Big readable warning banner across the top area, auto-sized to fit."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.9
    (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
    if tw > w - 32:
        scale *= (w - 32) / tw
        (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
    x = max(16, (w - tw) // 2)
    cv2.rectangle(frame, (x - 10, y - th - 10), (x + tw + 10, y + 10), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), font, scale, colour, 2, cv2.LINE_AA)


def draw_speed_meter(frame, tracker: DabTracker) -> None:
    """Live wrist-speed bar; white tick marks the required full-dab speed."""
    h, w = frame.shape[:2]
    speed = max(tracker.left_speed, tracker.right_speed)
    max_scale = max(tracker.min_speed * 2.0, 1.0)
    bar_w, bar_h = int(w * 0.30), 14
    x0, y0 = 16, h - bar_h - 28
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), (60, 60, 60), -1)
    filled = int(bar_w * min(speed / max_scale, 1.0))
    colour = (80, 220, 80) if speed >= tracker.min_speed else (200, 200, 200)
    cv2.rectangle(frame, (x0, y0), (x0 + filled, y0 + bar_h), colour, -1)
    tick_x = x0 + int(bar_w * tracker.min_speed / max_scale)
    cv2.line(frame, (tick_x, y0 - 5), (tick_x, y0 + bar_h + 5), (255, 255, 255), 2)
    cv2.putText(frame, f"wrist speed {speed:.1f} / {tracker.min_speed:.1f} needed",
                (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Dab Tracking - count dabs from your webcam.")
    ap.add_argument("--min-speed", type=float, default=2.0,
                    help="full-dab wrist speed, shoulder-widths/sec (default 2)")
    ap.add_argument("--half-min-speed", type=float, default=1.4,
                    help="half-dab swipe speed, shoulder-widths/sec (default 1.4)")
    ap.add_argument("--debug", action="store_true",
                    help="print speeds vs thresholds and draw pose diagnostics on the video")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    args = ap.parse_args()

    tracker = DabTracker(min_speed=args.min_speed, half_min_speed=args.half_min_speed)
    sounds = SoundPlayer()
    overlay = Overlay()

    landmarker = make_landmarker(ensure_model())
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}.", file=sys.stderr)
        return 1

    print("Dab Tracking running - Q or Escape to quit.")
    start = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror, like a selfie view
            now = time.monotonic()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int((now - start) * 1000))

            dab_side = None
            pose = None
            if result.pose_landmarks:
                pose = pose_from_landmarks(result.pose_landmarks[0])
                dab_side = full_dab_side(pose)
                events: list[DabEvent] = tracker.update(pose, now)
                for event in events:
                    # Two HUSS popups per dab (one at each hand), but the
                    # sound and counter still fire once per dab.
                    overlay.add_huss_pair(pose.left_wrist, pose.right_wrist, now)
                    sounds.play_next()
                    print(f"{event.kind.upper()} DAB ({event.side}) "
                          f"speed {event.speed:.1f}  |  full {tracker.full_count}  "
                          f"half {tracker.half_count}")
                draw_skeleton(frame, pose)
                draw_hand_brackets(frame, pose, dab_side)
                if args.debug:
                    diag = dab_diagnostics(pose)
                    fh = frame.shape[0]
                    cv2.putText(frame, diag["summary"], (16, fh - 84),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
                                cv2.LINE_AA)
                    cv2.putText(frame,
                                f"peak L {tracker.left_peak_speed:.1f}  "
                                f"R {tracker.right_peak_speed:.1f}  "
                                f"(full needs {tracker.min_speed:.1f})",
                                (16, fh - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 255, 255), 2, cv2.LINE_AA)
                    print(f"debug: L speed {tracker.left_speed:.2f}  "
                          f"R speed {tracker.right_speed:.2f}  "
                          f"(full needs {tracker.min_speed:.2f}, "
                          f"half needs {tracker.half_min_speed:.2f} over "
                          f"{tracker.half_min_distance:.2f} sw)  pose={dab_side}")
                if tracker.too_slow:
                    cv2.putText(frame, "too slow - snap it!", (16, 118),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 80, 255), 2,
                                cv2.LINE_AA)
            else:
                dab_side = None

            # Framing guidance is always on: most 'it never counts'
            # reports are really 'the camera cannot see the whole dab'.
            draw_framing_guide(frame)
            if pose is None:
                draw_banner(
                    frame,
                    "No person detected - face the camera, good light, step back",
                    76,
                )
            elif pose.shoulder_width > 0.42 or (
                pose.nose is not None and pose.nose.y < 0.06
            ):
                draw_banner(
                    frame,
                    "TOO CLOSE - step back until head + both hands fit with margin",
                    76,
                )

            overlay.draw(frame, now)
            draw_speed_meter(frame, tracker)
            cv2.putText(frame, f"FULL {tracker.full_count}   HALF {tracker.half_count}",
                        (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                        cv2.LINE_AA)
            cv2.imshow("Dab Tracking", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
