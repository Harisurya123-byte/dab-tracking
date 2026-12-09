#!/bin/bash
# macOS launcher: double-click to run Dab Tracking.
cd "$(dirname "$0")" || exit 1
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q -r requirements.txt
python dab_tracking.py
