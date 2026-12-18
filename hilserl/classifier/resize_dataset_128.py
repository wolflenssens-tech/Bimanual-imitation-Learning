"""Make a 128x128 copy of a LeRobot dataset (all cameras resized, no crop) for the reward classifier.

The installed reward classifier hard-codes a 4x4 feature map (modeling_classifier.py:169), so it only
works on 128x128 images. Everything except the image keys is copied unchanged (incl. next.reward).
Writes a NEW local dataset; source untouched; nothing uploaded.

Run:  python resize_dataset_128.py                      (full: wolfL/bimanual_classifier -> wolfL/bimanual_classifier_128)
      python resize_dataset_128.py --limit 2 --dst wolfL/bimanual_classifier_128_smoke   (smoke test, 2 episodes)
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.v2.functional as F
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset

HOME = Path.home() / ".cache/huggingface/lerobot"
SIZE = (128, 128)
SKIP = ("task_index", "timestamp", "episode_index", "frame_index", "index", "task")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="wolfL/bimanual_classifier")
    ap.add_argument("--dst", default="wolfL/bimanual_classifier_128")
    ap.add_argument("--limit", type=int, default=None, help="only first N episodes (smoke test)")
    a = ap.parse_args()

    dst_root = HOME / a.dst
    if dst_root.exists():
        sys.exit(f"{dst_root} exists; remove it first")

    src = LeRobotDataset(a.src, root=HOME / a.src)
    cams = list(src.meta.video_keys)
    feats = copy.deepcopy(src.meta.info.features)
    for k in cams:
        names = feats[k].get("names")
        feats[k]["shape"] = [SIZE[0], SIZE[1], 3]  # HWC, like the source
        feats[k]["names"] = names
    for k in SKIP[:-1]:
        feats.pop(k, None)

    dst = LeRobotDataset.create(repo_id=a.dst, fps=int(src.fps), root=dst_root,
                                robot_type=src.meta.robot_type, features=feats, use_videos=True)

    n_eps = src.meta.total_episodes if a.limit is None else min(a.limit, src.meta.total_episodes)
    eps = src.meta.episodes
    for ep in tqdm(range(n_eps), desc="episodes"):
        lo, hi = eps["dataset_from_index"][ep], eps["dataset_to_index"][ep]
        for i in range(lo, hi):
            fr = src[i]
            new = {}
            for k, v in fr.items():
                if k in SKIP:
                    continue
                if k in cams:  # float CHW [0,1] -> resize -> uint8 HWC
                    v = F.resize(v, list(SIZE), antialias=True).clamp(0, 1)
                    v = (v * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
                elif isinstance(v, torch.Tensor) and v.dim() == 0:
                    v = v.unsqueeze(0)
                new[k] = v
            new["task"] = fr["task"]
            dst.add_frame(new)
        dst.save_episode()
    dst.finalize()
    print("done:", dst_root, "episodes", n_eps)


if __name__ == "__main__":
    main()
