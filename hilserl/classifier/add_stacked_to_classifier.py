"""Add recorded 'stacked' episodes (every frame reward 1.0) to the 128x128 classifier dataset, so the classifier sees the stack
with the arms in other places than "home".  Resizes them to 128x128 the same way as resize_dataset_128.py, labels every frame
1.0, merges them after the base dataset (concatenate_videos=False, see PLAN.md 2026-12-15) and verifies by decoding frames.

  python add_stacked_to_classifier.py --src-root <recorded folder> [<more folders>] --base-root <relabelled 128 dataset with videos> --work-dir <empty folder>
  ... --push     also replace wolfL/bimanual_classifier on the Hub with the merged result and move its v3.0 tag

Sources and base are never modified; everything is built under --work-dir.
"""
import argparse
import copy
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.v2.functional as F
from tqdm import tqdm

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import REWARD

REPO = "wolfL/bimanual_classifier"
SIZE = (128, 128)
SKIP = ("task_index", "timestamp", "episode_index", "frame_index", "index", "task")


def resize_and_label(src_root: Path, base: LeRobotDataset, dst_root: Path, repo_id: str, label: float) -> LeRobotDataset:
    src = LeRobotDataset(repo_id + "_src", root=src_root)
    cams = list(src.meta.video_keys)
    assert sorted(cams) == sorted(base.meta.video_keys), (cams, base.meta.video_keys)
    feats = copy.deepcopy(base.meta.info.features)  # same feature layout as the base, so the merge accepts it
    for k in SKIP[:-1]:
        feats.pop(k, None)
    for k in ("action", "observation.state"):
        assert list(src.meta.info.features[k]["shape"]) == list(feats[k]["shape"]), k
    dst = LeRobotDataset.create(repo_id=repo_id, fps=int(src.fps), root=dst_root, robot_type=src.meta.robot_type,
                                features=feats, use_videos=True)
    eps = src.meta.episodes
    for ep in tqdm(range(src.meta.total_episodes), desc=f"resize+label {src_root.name}"):
        for i in range(eps["dataset_from_index"][ep], eps["dataset_to_index"][ep]):
            fr = src[i]
            new = {}
            for k, v in fr.items():
                if k in SKIP:
                    continue
                if k in cams:
                    v = F.resize(v, list(SIZE), antialias=True).clamp(0, 1)
                    v = (v * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
                elif isinstance(v, torch.Tensor) and v.dim() == 0:
                    v = v.unsqueeze(0)
                new[k] = v
            new[REWARD] = np.array([label], dtype=np.float32)
            new["task"] = fr["task"]
            dst.add_frame(new)
        dst.save_episode()
    dst.finalize()
    return LeRobotDataset(repo_id, root=dst_root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", nargs="+", required=True)
    ap.add_argument("--base-root", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--label", type=float, default=1.0)
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    work = Path(a.work_dir)
    if work.exists():
        sys.exit(f"{work} exists; remove it first")
    work.mkdir(parents=True)

    base = LeRobotDataset(REPO, root=Path(a.base_root))
    parts = [resize_and_label(Path(r), base, work / f"new{i}", f"wolfL/stacked_part{i}", a.label)
             for i, r in enumerate(a.src_root)]
    merged_root = work / "merged"
    merge_datasets([base, *parts], output_repo_id=REPO, output_dir=merged_root, concatenate_videos=False)

    # ---- verify -------------------------------------------------------------------------------------------------
    m = LeRobotDataset(REPO, root=merged_root)
    n_base_ep, n_base_fr = base.meta.total_episodes, base.meta.total_frames
    exp_ep = n_base_ep + sum(p.meta.total_episodes for p in parts)
    exp_fr = n_base_fr + sum(p.meta.total_frames for p in parts)
    hf = m.hf_dataset.with_format("numpy")
    r, ep, idx = (np.asarray(hf[c]).reshape(-1) for c in (REWARD, "episode_index", "index"))
    base_hf = base.hf_dataset.with_format("numpy")
    base_pos = int(np.asarray(base_hf[REWARD]).sum())
    ok = m.meta.total_episodes == exp_ep and m.meta.total_frames == exp_fr == len(r) and bool((idx == np.arange(len(idx))).all())
    ok &= int(r[:n_base_fr].sum()) == base_pos  # base labels untouched
    ok &= bool((r[n_base_fr:] == a.label).all())  # every new frame labelled
    print(f"episodes {n_base_ep} + {exp_ep - n_base_ep} -> {m.meta.total_episodes} (expect {exp_ep})   frames {m.meta.total_frames} (expect {exp_fr})")
    print(f"positives: base {base_pos} + new {int(r[n_base_fr:].sum())} = {int(r.sum())} ({r.mean():.2%})")
    # decode a few frames of the new episodes and of the base: right shape, not black, not identical
    probe = [0, n_base_fr - 1, n_base_fr, n_base_fr + (exp_fr - n_base_fr) // 2, exp_fr - 1]
    for i in probe:
        x = m[i]
        for k in m.meta.video_keys:
            t = x[k]
            ok &= tuple(t.shape) == (3, 128, 128) and float(t.mean()) > 0.02
        print(f"  frame {i:6d} ep {int(x['episode_index']):3d} reward {float(x[REWARD]):.0f} top mean {float(x['observation.images.top'].mean()):.3f}")
    print("VERIFY:", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)

    if a.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(merged_root), ignore_patterns=[".cache/**"],
                          delete_patterns=["data/**", "meta/**", "videos/**"],
                          commit_message=f"add {exp_ep - n_base_ep} stacked episodes (all frames reward {a.label:g}), arms in varied positions")
        api.delete_tag(REPO, tag="v3.0", repo_type="dataset")
        api.create_tag(REPO, tag="v3.0", revision="main", repo_type="dataset")
        refs = api.list_repo_refs(REPO, repo_type="dataset")
        print("pushed; v3.0 ->", [(t.name, t.target_commit[:8]) for t in refs.tags], "main", [b.target_commit[:8] for b in refs.branches])


if __name__ == "__main__":
    main()
