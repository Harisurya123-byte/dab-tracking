# Dab Tracking

Count your dabs from a webcam. Stand in front of the camera and dab:
a **full dab** is one arm snapped straight out diagonally upward while the
other folds across your face, and a **half dab** is both arms swiping fast
to the same side. Every good one pops a **HUSS** next to the hand that made
the move and plays a sound.

Pose detection uses Google's MediaPipe Pose Landmarker (shoulders, elbows
and wrists). The detection rules are plain geometry plus a wrist-speed
check, in `dabs.py`, with no camera or model code in it, so they are fully
unit-tested without a webcam.

## Run it

You need Python 3.12 and a webcam. The first run downloads the pose model
(about 9 MB) from Google, so you need internet for that; the model is kept
in your temp folder and is not part of this repo.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python dab_tracking.py
```

Or use the launcher for your platform: `Start.command` (macOS),
`start.sh` (Linux), or `start.bat` (Windows). They create the virtual
environment, install the requirements and start the tracker.

Press **Q** or **Escape** to quit.

## What you see

- A **HUSS** popup next to the hand that made the move, each in its own
  colour, tilt and size. It floats up and fades after about two seconds, and
  quick successive dabs stack up their own popups.
- **Corner-bracket boxes** around each hand. The straight arm's hand turns
  **gold** while you are holding a full dab.
- `too slow - snap it!` if your pose is a correct dab but you moved into
  it too slowly. A dab is a snap, not a stretch.
- A **live wrist-speed meter** in the corner, with a white tick at the
  speed a full dab requires.
- Counters for full and half dabs in the top corner.

## The rules

- **Full dab** - straight arm diagonally up, other arm folded across the
  face, and the straight arm's wrist has to arrive fast: **2 shoulder
  widths per second** by default, judged by the wrist's *peak* speed in
  the moment before the pose lands (by the landing frame itself your
  wrist has already decelerated). Speed is measured relative to your
  shoulders, so walking or leaning does not count. You must drop out of
  the pose briefly before the next dab can count.
- **Half dab** - both wrists swipe to the same side, each moving about a
  third of a shoulder width, at **1.4 shoulder widths per second** by
  default. If the swipe ends in a full dab pose, a full dab counts
  instead. Swiping back counts again; dropping your arms after a full
  dab does not (that is vertical, not a swipe).

## Options

```
python dab_tracking.py [--min-speed N] [--half-min-speed N] [--camera N] [--debug]
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--min-speed` | `2` | Full-dab wrist speed, in shoulder widths per second |
| `--half-min-speed` | `1.4` | Half-dab swipe speed, in shoulder widths per second |
| `--camera` | `0` | Camera index |
| `--debug` | off | Print speeds vs thresholds, and draw live pose diagnostics (straight/folded per side, peak speeds) on the video |

## Sound

On every counted dab the next file in the `sounds/` folder is played, in
filename order, looping back to the start. Playback is best-effort and
cross-platform (`afplay` on macOS, `winsound` for WAV on Windows,
`paplay` / `aplay` / `ffplay` on Linux) and fails silently if nothing can
play. A few small synthetic pop sounds are included; drop in your own
files (for example `huss1.wav`, `huss2.wav`, ...) to use those instead.
See `sounds/README.md`.

## Files

| File | What it is |
| --- | --- |
| `dab_tracking.py` | Camera app: model loading, main loop, drawing (popups, hand brackets, speed meter), sound |
| `dabs.py` | Pure pose and speed detection logic. No camera or model imports, unit-testable |
| `tests/test_dabs.py` | Camera-free pytest tests for the detection logic |
| `sounds/` | Sound files played on a dab, plus a README |
| `requirements.txt` | `mediapipe`, `opencv-python`, `numpy` |
| `Start.command` / `start.sh` / `start.bat` | One-click launchers |

## Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

The tests only need `dabs.py` (standard library only), so they run without
a camera, MediaPipe or OpenCV installed.
