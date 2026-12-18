"""Trim the idle tail off chosen episodes of a local LeRobot v3 dataset (writes a new copy).

Usage:
    python trim_episode_tails.py SRC_ROOT OUT_ROOT --episodes 8 20 30 [--keep-s 0.4] [--repo-id wolfL/xxx]

SRC_ROOT is never modified. OUT_ROOT must not exist; it becomes a full copy with the tails cut.

What is cut: everything after (last moving frame + keep-s seconds). "Moving" uses the same rule as
check_dataset.py (arm-joint speed above 5% of the episode's 90th-percentile speed, grippers excluded).

How (no video is re-encoded):
  - data parquet: tail rows of those episodes are dropped, `index` is renumbered globally
  - meta/episodes: `length`, `dataset_from_index/to_index` (all episodes) and the three video
    `to_timestamp` of the trimmed episodes are updated; their per-episode numeric stats are recomputed
  - info.json `total_frames` and stats.json (numeric features) are updated
  - the video files keep the unused tail frames; nothing references them any more
Per-episode and global image stats are left as they were (they are sampled estimates; the change is tiny).
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

MOVING_FRAC = 0.05


def read_files(pattern_dir: Path):
    out = []
    for f in sorted(pattern_dir.rglob("*.parquet")):
        t = pq.read_table(f)
        out.append((f, t.schema, t.to_pandas()))
    return out


def write_back(files, dfs):
    for (f, schema, _), df in zip(files, dfs, strict=True):
        pq.write_table(pa.Table.from_pandas(df.reset_index(drop=True), schema=schema, preserve_index=False), f)


def cut_length(a: np.ndarray, rng: np.ndarray, fps: float, keep_frames: int, grip: list[int]) -> int:
    arm = [i for i in range(a.shape[1]) if i not in grip]
    speed = np.linalg.norm(np.diff(a[:, arm] / rng[arm], axis=0), axis=1) * fps
    thr = MOVING_FRAC * np.percentile(speed, 90)
    moving = np.where(speed >= max(thr, 1e-9))[0]
    if len(moving) == 0:
        return len(a)
    return int(min(len(a), moving[-1] + 2 + keep_frames))  # speed[i] is the step i -> i+1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--episodes", type=int, nargs="+", required=True)
    ap.add_argument("--keep-s", type=float, default=0.4)
    ap.add_argument("--repo-id", default="wolfL/bimanual_block_stacking_v3")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists")
    shutil.copytree(src, out)

    info = json.loads((out / "meta/info.json").read_text())
    fps = float(info["fps"])
    keep = round(args.keep_s * fps)
    cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]

    dfiles = read_files(out / "data")
    mfiles = read_files(out / "meta/episodes")
    data = pd.concat([d for _, _, d in dfiles], ignore_index=True)
    meta = pd.concat([m for _, _, m in mfiles], ignore_index=True)
    assert list(meta["episode_index"]) == sorted(meta["episode_index"]), "episodes not in order"

    allact = np.stack(data["action"].to_numpy()).astype(float)
    rng = np.maximum(allact.max(0) - allact.min(0), 1e-6)
    grip = [i for i in range(allact.shape[1]) if i % 6 == 5]

    new_len = {}
    for e in args.episodes:
        ep = data[data["episode_index"] == e].sort_values("frame_index")
        n = cut_length(np.stack(ep["action"].to_numpy()).astype(float), rng, fps, keep, grip)
        if n < len(ep):
            new_len[e] = n
            print(f"episode {e}: {len(ep)} -> {n} frames ({(len(ep) - n) / fps:.2f} s removed)")
        else:
            print(f"episode {e}: nothing to trim")

    # untrimmed episodes: how do the library's video windows relate to length? (sanity check on to_timestamp)
    r0 = meta.iloc[0]
    for cam in cams:
        d = r0[f"videos/{cam}/to_timestamp"] - r0[f"videos/{cam}/from_timestamp"]
        assert abs(d - r0["length"] / fps) < 2 / fps, f"unexpected video window for {cam}: {d} vs {r0['length'] / fps}"

    # data: drop tail rows, renumber index
    drop = np.zeros(len(data), dtype=bool)
    for e, n in new_len.items():
        drop |= ((data["episode_index"] == e) & (data["frame_index"] >= n)).to_numpy()
    data = data[~drop].sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    data["index"] = np.arange(len(data), dtype=data["index"].dtype)

    # meta
    for i, r in meta.iterrows():
        e = int(r["episode_index"])
        if e in new_len:
            meta.at[i, "length"] = new_len[e]
            for cam in cams:
                meta.at[i, f"videos/{cam}/to_timestamp"] = r[f"videos/{cam}/from_timestamp"] + new_len[e] / fps
    lens = meta["length"].to_numpy().astype(np.int64)
    ends = np.cumsum(lens)
    meta["dataset_from_index"] = (ends - lens).astype(meta["dataset_from_index"].dtype)
    meta["dataset_to_index"] = ends.astype(meta["dataset_to_index"].dtype)
    assert (data.groupby("episode_index").size().to_numpy() == lens).all(), "data rows do not match meta lengths"

    # per-episode numeric stats of the trimmed episodes
    from lerobot.datasets.compute_stats import compute_episode_stats

    feats = info["features"]
    numeric = [k for k, v in feats.items() if v["dtype"] not in ("image", "video", "string")]
    for e in new_len:
        ep = data[data["episode_index"] == e]
        ed = {k: (np.stack(ep[k].to_numpy()) if hasattr(ep[k].iloc[0], "__len__") else ep[k].to_numpy()) for k in numeric}
        st = compute_episode_stats(ed, {k: feats[k] for k in numeric})
        i = meta.index[meta["episode_index"] == e][0]
        for k, d in st.items():
            for s, v in d.items():
                col = f"stats/{k}/{s}"
                if col in meta.columns:
                    meta[col] = meta[col].astype(object)
                    meta.at[i, col] = np.asarray(v).reshape(-1).tolist()

    # write back, splitting by the original file sizes
    pos = 0
    ddfs = []
    for _, _, d in dfiles:
        n_eps = set(d["episode_index"])
        ddfs.append(data[data["episode_index"].isin(n_eps)])
    write_back(dfiles, ddfs)
    pos, mdfs = 0, []
    for _, _, m in mfiles:
        mdfs.append(meta.iloc[pos : pos + len(m)])
        pos += len(m)
    write_back(mfiles, mdfs)

    info["total_frames"] = int(len(data))
    (out / "meta/info.json").write_text(json.dumps(info, indent=4))

    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_tools import recompute_stats

    ds = LeRobotDataset(args.repo_id, root=out)
    recompute_stats(ds, skip_image_video=True)
    print(f"done: {len(meta)} episodes, {len(data)} frames, {len(new_len)} episodes trimmed -> {out}")


if __name__ == "__main__":
    main()
