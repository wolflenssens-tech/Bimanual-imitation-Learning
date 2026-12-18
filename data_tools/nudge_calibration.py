"""Shift one joint's zero on the right follower by a few degrees.

Usage:
    python nudge_calibration.py shoulder_pan 5
    python nudge_calibration.py shoulder_lift -3

A positive value makes the same recorded command end up further in the joint's positive
direction. Nudges add up. The original file is saved once as *.json.bak; copy it back to undo.
Only the calibration file changes. On the next connect, LeRobot asks whether to use it: press Enter.
"""

import argparse
import json
import shutil
from pathlib import Path

CALIBRATION = (
    Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/bimanual_follower_right.json"
)
TICKS_PER_DEGREE = 4095 / 360  # same conversion LeRobot uses in degrees mode
MAX_NUDGE_DEG = 20

parser = argparse.ArgumentParser()
parser.add_argument("joint", choices=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"])
parser.add_argument("degrees", type=float)
parser.add_argument("--file", type=Path, default=CALIBRATION)
args = parser.parse_args()

if abs(args.degrees) > MAX_NUDGE_DEG:
    parser.error(f"nudge at most {MAX_NUDGE_DEG} degrees at a time")

calibration = json.loads(args.file.read_text())
joint = calibration[args.joint]
ticks = round(args.degrees * TICKS_PER_DEGREE)
new_min, new_max = joint["range_min"] + ticks, joint["range_max"] + ticks
if new_min < 0 or new_max > 4095:
    parser.error(f"range would leave 0..4095: {new_min}..{new_max}")

backup = args.file.with_name(args.file.name + ".bak")
if not backup.exists():
    shutil.copy2(args.file, backup)

print(f"{args.joint}: {joint['range_min']}..{joint['range_max']} -> {new_min}..{new_max} ({args.degrees:+g} deg)")
joint["range_min"], joint["range_max"] = new_min, new_max
args.file.write_text(json.dumps(calibration, indent=4))
