"""Label every frame of a fail dataset reward 0.0, then merge it after the existing classifier dataset.

Builds NEW local datasets only (sources untouched, nothing uploaded).
  fail source : wolfL/bimanual_fail2            (local cache copy, matches Hub: 18 ep)
  labeled copy: wolfL/bimanual_fail2_labeled    (next.reward = 0.0 everywhere)
  merged      : wolfL/bimanual_classifier_v2    (= bimanual_classifier + labeled fail2)

Run:  .venv\\Scripts\\python.exe merge_fail_into_classifier.py          (build + verify)
      .venv\\Scripts\\python.exe merge_fail_into_classifier.py --push   (upload merged, private)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from lerobot.datasets.dataset_tools import add_features, merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import REWARD

HOME = Path.home() / ".cache/huggingface/lerobot"
CLASSIFIER = "wolfL/bimanual_classifier"
FAIL = "wolfL/bimanual_fail2"
FAIL_LABELED = "wolfL/bimanual_fail2_labeled"
MERGED = "wolfL/bimanual_classifier_v2"


def build():
    for rid in (FAIL_LABELED, MERGED):
        if (HOME / rid).exists():
            sys.exit(f"{HOME / rid} already exists; remove it first")
    cls = LeRobotDataset(CLASSIFIER, root=HOME / CLASSIFIER)
    fail = LeRobotDataset(FAIL, root=HOME / FAIL)
    if REWARD in fail.features:
        sys.exit(f"{FAIL} already has {REWARD}; decide how to handle it")
    zeros = np.zeros((fail.meta.total_frames, 1), dtype=np.float32)
    labeled = add_features(
        fail, {REWARD: (zeros, {"dtype": "float32", "shape": [1], "names": None})},
        output_dir=HOME / FAIL_LABELED, repo_id=FAIL_LABELED,
    )
    # concatenate_videos=False: True produced corrupt video timestamps earlier (see PLAN.md 2026-12-15)
    merge_datasets([cls, labeled], output_repo_id=MERGED, output_dir=HOME / MERGED,
                   concatenate_videos=False)


def verify():
    cls = LeRobotDataset(CLASSIFIER, root=HOME / CLASSIFIER)
    fail = LeRobotDataset(FAIL, root=HOME / FAIL)
    m = LeRobotDataset(MERGED, root=HOME / MERGED)
    exp_ep = cls.meta.total_episodes + fail.meta.total_episodes
    exp_fr = cls.meta.total_frames + fail.meta.total_frames
    print(f"episodes: {cls.meta.total_episodes} + {fail.meta.total_episodes} -> {m.meta.total_episodes} (expect {exp_ep})")
    print(f"frames:   {cls.meta.total_frames} + {fail.meta.total_frames} -> {m.meta.total_frames} (expect {exp_fr})")
    f = m.features[REWARD]
    print(f"{REWARD}: dtype={f['dtype']} shape={f['shape']}")
    hf = m.hf_dataset.with_format("numpy")
    r = np.asarray(hf[REWARD]).reshape(-1)
    ep = np.asarray(hf["episode_index"]).reshape(-1)
    idx = np.asarray(hf["index"]).reshape(-1)
    ok = (m.meta.total_episodes == exp_ep and m.meta.total_frames == exp_fr and len(r) == exp_fr
          and f["dtype"] == "float32" and list(f["shape"]) == [1] and bool((idx == np.arange(len(idx))).all()))
    bad = [e for e in range(m.meta.total_episodes)
           if r[ep == e].sum() != (10 if e < cls.meta.total_episodes else 0)]
    print(f"episodes with wrong positive count: {len(bad)} {bad[:5]}")
    print(f"success episodes (10 positives): {cls.meta.total_episodes}, fail episodes (0 positives): {fail.meta.total_episodes}")
    print(f"positive frames: {int(r.sum())}/{len(r)} = {r.mean():.4%}")
    print("VERIFY:", "PASS" if ok and not bad else "FAIL")


def push():
    LeRobotDataset(MERGED, root=HOME / MERGED).push_to_hub(private=True)
    print(f"https://huggingface.co/datasets/{MERGED}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    if a.push:
        push()
    else:
        build()
        verify()
