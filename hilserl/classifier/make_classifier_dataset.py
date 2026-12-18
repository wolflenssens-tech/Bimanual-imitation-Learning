"""Build a reward-classifier dataset: label the last LAST_N_FRAMES of every episode 1.0, rest 0.0.

Writes a NEW local dataset (never modifies the source, never uploads).
Upload is a separate step: run with --push after checking the verification output.

Run:  .venv\\Scripts\\python.exe make_classifier_dataset.py            (build + verify)
      .venv\\Scripts\\python.exe make_classifier_dataset.py --push     (upload existing local target, private)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from lerobot.datasets.dataset_tools import add_features, remove_feature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import REWARD

SOURCE_REPO_ID = "wolfL/bimanual_block_stacking_v4"
# The cache folder for SOURCE_REPO_ID holds a stale 106-episode copy; the 204-episode state
# (equal to the Hub v4) is this folder.
SOURCE_ROOT = Path.home() / ".cache/huggingface/lerobot/wolfL/bimanual_block_stacking_v4_rm16_68"
TARGET_REPO_ID = "wolfL/bimanual_classifier"
TARGET_ROOT = Path.home() / ".cache/huggingface/lerobot" / TARGET_REPO_ID
EXPECTED_EPISODES = 204
LAST_N_FRAMES = 10


def build():
    src = LeRobotDataset(SOURCE_REPO_ID, root=SOURCE_ROOT)
    print(f"episodes={src.meta.total_episodes} fps={src.fps} frames={src.meta.total_frames}")
    print("features:", list(src.features))
    if src.meta.total_episodes != EXPECTED_EPISODES:
        sys.exit(f"Expected {EXPECTED_EPISODES} episodes, got {src.meta.total_episodes}")
    if TARGET_ROOT.exists():
        sys.exit(f"{TARGET_ROOT} already exists; remove it or pick another target")

    if REWARD in src.features:
        print(f"{REWARD} already present; removing first")
        src = remove_feature(src, REWARD, output_dir=TARGET_ROOT.with_name(TARGET_ROOT.name + "_tmp"),
                             repo_id=TARGET_REPO_ID + "_tmp")

    eps = src.meta.episodes
    reward = np.zeros(src.meta.total_frames, dtype=np.float32)
    for ep in range(len(eps)):
        lo, hi = eps["dataset_from_index"][ep], eps["dataset_to_index"][ep]
        reward[max(lo, hi - LAST_N_FRAMES):hi] = 1.0

    out = add_features(
        src,
        {REWARD: (reward.reshape(-1, 1), {"dtype": "float32", "shape": [1], "names": None})},
        output_dir=TARGET_ROOT,
        repo_id=TARGET_REPO_ID,
    )
    return out


def verify():
    src = LeRobotDataset(SOURCE_REPO_ID, root=SOURCE_ROOT)
    tgt = LeRobotDataset(TARGET_REPO_ID, root=TARGET_ROOT)
    print(f"episodes: src={src.meta.total_episodes} tgt={tgt.meta.total_episodes}")
    print(f"frames:   src={src.meta.total_frames} tgt={tgt.meta.total_frames}")
    f = tgt.features[REWARD]
    print(f"{REWARD} feature: dtype={f['dtype']} shape={f['shape']}")
    ok = (tgt.meta.total_episodes == EXPECTED_EPISODES == src.meta.total_episodes
          and tgt.meta.total_frames == src.meta.total_frames
          and f["dtype"] == "float32" and list(f["shape"]) == [1])

    hf = tgt.hf_dataset.with_format("numpy")
    r = np.asarray(hf[REWARD]).reshape(-1)
    ep_idx = np.asarray(hf["episode_index"]).reshape(-1)
    idx = np.asarray(hf["index"]).reshape(-1)
    ok &= bool((idx == np.arange(len(idx))).all())
    bad = []
    for ep in range(tgt.meta.total_episodes):
        m = ep_idx == ep
        n, length = int(r[m].sum()), int(m.sum())
        last_ok = r[m][-min(LAST_N_FRAMES, length):].all() and r[m][:-LAST_N_FRAMES].sum() == 0
        if n != min(LAST_N_FRAMES, length) or not last_ok:
            bad.append((ep, n, length))
    print(f"episodes with wrong positive count/position: {len(bad)} {bad[:5]}")
    print(f"positive frames: {int(r.sum())}/{len(r)} = {r.mean():.4%}")
    print("VERIFY:", "PASS" if ok and not bad else "FAIL")


def push():
    tgt = LeRobotDataset(TARGET_REPO_ID, root=TARGET_ROOT)
    tgt.push_to_hub(private=True)
    print(f"https://huggingface.co/datasets/{TARGET_REPO_ID}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true", help="upload the already-built local target (private)")
    args = ap.parse_args()
    if args.push:
        push()
    else:
        build()
        verify()
