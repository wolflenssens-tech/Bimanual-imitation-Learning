"""Delete episodes from the 128x128 classifier dataset and (optionally) replace wolfL/bimanual_classifier on the Hub.

  python delete_episodes_from_classifier.py --src-root <local copy of the Hub dataset> --delete 199 --work-dir <new folder>
  ... --push      replace the Hub dataset's files with the result and move its v3.0 tag

Uses lerobot's delete_episodes (re-encodes the video files that mix kept and deleted episodes; later episodes are renumbered
down by one per deleted episode). Verifies before pushing: the source equals the Hub, every other episode keeps its rewards,
fail episodes stay all 0, frames decode.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lerobot.datasets.dataset_tools import delete_episodes
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import REWARD

REPO = "wolfL/bimanual_classifier"


def rewards_by_episode(ds: LeRobotDataset) -> dict[int, np.ndarray]:
    hf = ds.hf_dataset.with_format("numpy")
    r, ep = np.asarray(hf[REWARD]).reshape(-1), np.asarray(hf["episode_index"]).reshape(-1)
    return {int(e): r[ep == e] for e in np.unique(ep)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--delete", type=int, nargs="+", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    work = Path(a.work_dir)
    if work.exists():
        sys.exit(f"{work} exists; remove it first")

    src = LeRobotDataset(REPO, root=Path(a.src_root))
    old = rewards_by_episode(src)

    # 0) the local source must be what is on the Hub right now
    from huggingface_hub import hf_hub_download

    hub = pd.read_parquet(hf_hub_download(REPO, "data/chunk-000/file-000.parquet", repo_type="dataset", revision="v3.0",
                                          force_download=True), columns=["episode_index", REWARD])
    assert len(hub) == src.meta.total_frames and src.meta.total_episodes == hub["episode_index"].nunique(), "source differs from the Hub"
    assert np.array_equal(hub[REWARD].to_numpy().reshape(-1), np.concatenate([old[e] for e in sorted(old)])), "rewards differ from the Hub"
    print(f"source equals the Hub: {src.meta.total_episodes} episodes, {src.meta.total_frames} frames", flush=True)

    # 1) delete
    new_ds = delete_episodes(src, a.delete, output_dir=work, repo_id=REPO)
    new_ds = LeRobotDataset(REPO, root=work)
    new = rewards_by_episode(new_ds)

    # 2) verify
    deleted = set(a.delete)
    keep = [e for e in sorted(old) if e not in deleted]
    exp_frames = src.meta.total_frames - sum(len(old[e]) for e in deleted)
    ok = new_ds.meta.total_episodes == len(keep) and new_ds.meta.total_frames == exp_frames
    ok &= sorted(new) == list(range(len(keep)))
    ok &= all(np.array_equal(new[i], old[e]) for i, e in enumerate(keep))  # every kept episode: same rewards, new number
    idx = np.asarray(new_ds.hf_dataset.with_format("numpy")["index"]).reshape(-1)
    ok &= bool((idx == np.arange(len(idx))).all())
    pos = int(sum(v.sum() for v in new.values()))
    print(f"episodes {src.meta.total_episodes} -> {new_ds.meta.total_episodes}, frames {src.meta.total_frames} -> {new_ds.meta.total_frames} (expect {exp_frames})")
    print(f"positives {int(sum(v.sum() for v in old.values()))} -> {pos} ({pos / new_ds.meta.total_frames:.2%})")
    # decode frames next to the cut and at the ends; compare with the same frames of the source
    n_before = sum(len(old[e]) for e in keep if e < min(deleted))  # first frame after the cut in the new dataset
    probes = [(0, 0), (n_before - 1, None), (n_before, None), (new_ds.meta.total_frames - 1, None)]
    src_first_after = sum(len(old[e]) for e in sorted(old) if e <= max(deleted))  # source frame index of the first frame after the cut
    for i, _ in probes:
        x = new_ds[i]
        for k in new_ds.meta.video_keys:
            ok &= tuple(x[k].shape) == (3, 128, 128) and float(x[k].mean()) > 0.02
    diff = float((new_ds[n_before]["observation.images.top"] - src[src_first_after]["observation.images.top"]).abs().mean())
    print(f"frame after the cut vs the same source frame: mean abs pixel diff {diff:.4f} (re-encode noise should be < 0.03)")
    ok &= diff < 0.03
    print("VERIFY:", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)

    # 3) push
    if a.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(work), ignore_patterns=[".cache/**"],
                          delete_patterns=["data/**", "meta/**", "videos/**"],
                          commit_message=f"delete episode(s) {sorted(deleted)} (renumbered): {new_ds.meta.total_episodes} episodes, {new_ds.meta.total_frames} frames")
        api.delete_tag(REPO, tag="v3.0", repo_type="dataset")
        api.create_tag(REPO, tag="v3.0", revision="main", repo_type="dataset")
        refs = api.list_repo_refs(REPO, repo_type="dataset")
        print("pushed; v3.0 ->", [(t.name, t.target_commit[:8]) for t in refs.tags], "main", [b.target_commit[:8] for b in refs.branches])


if __name__ == "__main__":
    main()
