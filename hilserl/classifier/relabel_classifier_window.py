"""Relabel the reward-classifier dataset: the last N frames of every SUCCESS episode are 1.0 (was 10 = 0.33 s at 30 fps,
too short: the stack looks identical for 45+ frames before the end). Episodes whose reward is all 0 (the fail episodes)
stay 0. Only data/ and meta/ are rewritten; the videos are untouched, so this takes seconds.

  python relabel_classifier_window.py --src-root <local copy of the 128x128 dataset> --dst-root <new folder> --n 30
  python relabel_classifier_window.py ... --push     # also upload data/ + meta/ to the Hub dataset and move its v3.0 tag

Lerobot loads a dataset by its v3.0 tag, so after pushing the tag has to point at the new commit (done here).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

REWARD = "next.reward"


def relabel(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Return a copy with the last n frames of every episode that has any positive reward set to 1.0."""
    df = df.copy()
    reward = df[REWARD].to_numpy(dtype=np.float32).copy()
    ep = df["episode_index"].to_numpy()
    for e in np.unique(ep):
        rows = np.flatnonzero(ep == e)  # rows are in frame order within the file
        if reward[rows].max() <= 0:
            continue  # fail episode: stays all 0
        reward[rows[-n:]] = 1.0
    df[REWARD] = reward
    return df


def stat_dict(x: np.ndarray) -> dict:
    q = {f"q{p:02d}": [float(np.quantile(x, p / 100))] for p in (1, 10, 50, 90, 99)}
    return {"min": [float(x.min())], "max": [float(x.max())], "mean": [float(x.mean())], "std": [float(x.std())],
            "count": [int(len(x))], **q}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--dst-root", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--repo-id", default="wolfL/bimanual_classifier")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    src, dst = Path(a.src_root), Path(a.dst_root)
    if dst.exists():
        raise SystemExit(f"{dst} exists; remove it first")
    for sub in ("data", "meta"):
        shutil.copytree(src / sub, dst / sub)

    data_files = sorted((dst / "data").rglob("*.parquet"))
    old = pd.concat([pd.read_parquet(f) for f in data_files])
    for f in data_files:
        pd.read_parquet(f).pipe(relabel, a.n).to_parquet(f, index=False)
    new = pd.concat([pd.read_parquet(f) for f in data_files])

    # global + per-episode reward stats, so the metadata matches the new labels
    stats_path = dst / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    stats[REWARD] = stat_dict(new[REWARD].to_numpy(dtype=np.float64))
    stats_path.write_text(json.dumps(stats, indent=4))
    ep_files = sorted((dst / "meta" / "episodes").rglob("*.parquet"))
    for f in ep_files:
        eps = pd.read_parquet(f)
        per_ep = [stat_dict(new.loc[new["episode_index"] == e, REWARD].to_numpy(dtype=np.float64))
                  for e in eps["episode_index"]]
        for k in per_ep[0]:  # one list-valued column per stat, like the original ([value] per row)
            eps[f"stats/{REWARD}/{k}"] = pd.Series([d[k] for d in per_ep], index=eps.index)
        eps.to_parquet(f, index=False)

    # verification
    per_ep_old = old.groupby("episode_index")[REWARD].sum()
    per_ep_new = new.groupby("episode_index")[REWARD].sum()
    succ = per_ep_old[per_ep_old > 0].index
    fail = per_ep_old[per_ep_old == 0].index
    assert len(old) == len(new) and (old["index"].to_numpy() == new["index"].to_numpy()).all()
    assert (per_ep_new[succ] == a.n).all(), "every success episode must have exactly n positives"
    assert (per_ep_new[fail] == 0).all(), "fail episodes must stay all 0"
    tails_ok = all(g[REWARD].to_numpy()[-a.n:].min() == 1.0 for _, g in new.groupby("episode_index") if g[REWARD].max() > 0)
    assert tails_ok, "positives must be the last n frames"
    print(f"frames {len(new)}  success episodes {len(succ)}  fail episodes {len(fail)}  "
          f"positives {int(new[REWARD].sum())} ({new[REWARD].mean():.2%}, was {old[REWARD].mean():.2%})  VERIFY PASS")

    if a.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(repo_id=a.repo_id, repo_type="dataset", folder_path=str(dst), allow_patterns=["data/**", "meta/**"],
                          commit_message=f"relabel: last {a.n} frames of success episodes are positive")
        api.delete_tag(a.repo_id, tag="v3.0", repo_type="dataset")
        api.create_tag(a.repo_id, tag="v3.0", revision="main", repo_type="dataset")
        refs = api.list_repo_refs(a.repo_id, repo_type="dataset")
        print("pushed; tag v3.0 -> main:", [(t.name, t.target_commit[:8]) for t in refs.tags], [b.target_commit[:8] for b in refs.branches])


if __name__ == "__main__":
    main()
