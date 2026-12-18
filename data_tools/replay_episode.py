"""Replay one recorded episode on the bimanual follower arms.

Wraps lerobot-replay. Robot ports and calibration id match Desktop/so-101.yaml.
Run with the project venv:  .venv\\Scripts\\python replay_episode.py [--episode 0]
"""
import argparse
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--episode", type=int, default=0)
p.add_argument("--repo-id", default="wolfL/bimanual_block_stacking_v2_clean")
p.add_argument("--root", default=None, help="local dataset folder (default: HF_LEROBOT_HOME/repo_id)")
p.add_argument("--left-port", default="COM9")
p.add_argument("--right-port", default="COM7")
p.add_argument("--robot-id", default="bimanual_follower")
p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
args = p.parse_args()

exe = Path(sys.executable).parent / "lerobot-replay.exe"
cmd = [
    str(exe),
    "--robot.type=bi_so_follower",
    f"--robot.id={args.robot_id}",
    "--robot.left_arm_config.port=" + args.left_port,
    "--robot.right_arm_config.port=" + args.right_port,
    "--robot.left_arm_config.use_degrees=true",
    "--robot.right_arm_config.use_degrees=true",
    f"--dataset.repo_id={args.repo_id}",
    f"--dataset.episode={args.episode}",
]
if args.root:
    cmd.append(f"--dataset.root={args.root}")

print(f"Replaying episode {args.episode} of {args.repo_id}")
print("The arms will move. Clear the workspace and put the arms at the episode's start pose.")
if not args.yes:
    input("Press Enter to start, Ctrl+C to abort... ")
sys.exit(subprocess.call(cmd))
