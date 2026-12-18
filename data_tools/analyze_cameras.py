"""Read-only camera check for a local LeRobot v3 dataset: swapped wrist streams and top-camera lag.

Usage:
    python analyze_cameras.py [dataset_root] [--cache motion.npz] [--csv out.csv]

Default root: ~/.cache/huggingface/lerobot/wolfL/bimanual_block_stacking_v2

It decodes every video once (downscaled, grayscale) and never writes into the dataset.
--cache stores the per-frame motion signals so a rerun skips decoding.

Idea: a camera mounted on an arm moves when that arm moves. Per episode we compare the
motion energy of each video (mean |frame_t - frame_t-1|) with each arm's joint speed
(from observation.state, gripper excluded).

1. Swapped wrists
   margin = [c(Lwrist, Larm) + c(Rwrist, Rarm)] - [c(Lwrist, Rarm) + c(Rwrist, Larm)]
   c = best Pearson correlation over lags of +-MAX_LAG frames.
   margin > +OK_MARGIN  -> ok, margin < -OK_MARGIN -> swapped, otherwise ambiguous
   (both arms often move together, so a small margin is not evidence either way).

2. Lag
   lag_x = frame shift that best aligns camera x's motion with the arm speed it follows
   (positive = the video shows the motion later than the state recorded it).
   top is compared with the summed speed of both arms; each wrist with its own arm
   (the other arm if that episode is marked swapped).
   rel_lag_top = lag_top - mean(lag_wrists): the top camera's delay relative to the wrists.
   Episodes whose rel_lag_top is more than LAG_FLAG_FRAMES away from the median are flagged.

These are heuristics on motion signals, not ground truth: look at flagged episodes
(`lerobot-dataset-viz`) before deleting or fixing anything.
"""

import argparse
import json
import sys
from pathlib import Path

import av
import numpy as np
import pandas as pd

DEFAULT_ROOT = Path.home() / ".cache/huggingface/lerobot/wolfL/bimanual_block_stacking_v2"
CAMS = {"left_wrist": "observation.images.left_wrist", "right_wrist": "observation.images.right_wrist", "top": "observation.images.top"}
ARM_JOINTS = {"left": list(range(0, 5)), "right": list(range(6, 11))}  # gripper (5, 11) excluded
MAX_LAG = 12  # frames (0.4 s at 30 fps)
SMOOTH = 5  # frames
OK_MARGIN = 0.15
LAG_FLAG_FRAMES = 3  # 100 ms at 30 fps
SKIP = 3  # first frames of an episode: the diff there crosses an episode cut in the shared video file


def video_motion(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame motion energy of one video file: (pts_seconds, energy), sorted by pts."""
    pts, prev, energy = [], None, []
    with av.open(str(path)) as ct:
        s = ct.streams.video[0]
        s.thread_type = "AUTO"
        for f in ct.decode(s):
            g = f.reformat(width=64, height=64, format="gray").to_ndarray().astype(np.float32)
            energy.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
            prev = g
            pts.append(float(f.pts * s.time_base))
    order = np.argsort(pts)
    return np.asarray(pts)[order], np.asarray(energy)[order]


def smooth(x: np.ndarray) -> np.ndarray:
    return np.convolve(x, np.ones(SMOOTH) / SMOOTH, mode="same")


def best_corr(video: np.ndarray, speed: np.ndarray) -> tuple[float, int]:
    """Max Pearson corr between video(t) and speed(t - lag) over lags; returns (corr, lag)."""
    best, best_lag = -2.0, 0
    for lag in range(-MAX_LAG, MAX_LAG + 1):
        if lag >= 0:
            a, b = video[lag:], speed[: len(speed) - lag]
        else:
            a, b = video[: len(video) + lag], speed[-lag:]
        if len(a) < 30 or a.std() < 1e-9 or b.std() < 1e-9:
            continue
        c = float(np.corrcoef(a, b)[0, 1])
        if c > best:
            best, best_lag = c, lag
    return best, best_lag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=str(DEFAULT_ROOT))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    root = Path(args.root)

    info = json.loads((root / "meta/info.json").read_text())
    fps = float(info["fps"])
    eps = pd.concat([pd.read_parquet(f) for f in sorted((root / "meta/episodes").rglob("*.parquet"))], ignore_index=True)
    eps = eps.sort_values("episode_index").reset_index(drop=True)
    data = pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))], ignore_index=True)
    data = data.sort_values(["episode_index", "frame_index"])

    # ---- motion signals per video file (cached) ----
    cache = Path(args.cache) if args.cache else None
    signals: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        signals = z["signals"].item()
        print(f"loaded cache {cache} ({len(signals)} video files)")
    else:
        files = sorted({(k, int(c), int(f)) for k, key in CAMS.items() for c, f in zip(eps[f"videos/{key}/chunk_index"], eps[f"videos/{key}/file_index"])})
        for i, (cam, c, f) in enumerate(files, 1):
            p = root / info["video_path"].format(video_key=CAMS[cam], chunk_index=c, file_index=f)
            print(f"[{i}/{len(files)}] decoding {p.relative_to(root)}", flush=True)
            signals[f"{cam}/{c}/{f}"] = video_motion(p)
        if cache:
            np.savez(cache, signals=np.array(signals, dtype=object))

    rows = []
    for _, ep in eps.iterrows():
        e = int(ep["episode_index"])
        d = data[data["episode_index"] == e]
        S = np.stack(d["observation.state"].to_numpy()).astype(float)
        n = len(S)
        speed = {a: np.linalg.norm(np.diff(S[:, j], axis=0), axis=1) * fps for a, j in ARM_JOINTS.items()}
        speed = {a: smooth(np.r_[v[0], v]) for a, v in speed.items()}  # back to length n
        sig = {}
        for cam, key in CAMS.items():
            pts, en = signals[f"{cam}/{int(ep[f'videos/{key}/chunk_index'])}/{int(ep[f'videos/{key}/file_index'])}"]
            t = float(ep[f"videos/{key}/from_timestamp"]) + np.arange(n) / fps
            idx = np.clip(np.searchsorted(pts, t - 0.5 / fps), 0, len(pts) - 1)
            sig[cam] = smooth(en[idx])
        sl = slice(SKIP, None)
        c = {(cam, arm): best_corr(sig[cam][sl], speed[arm][sl]) for cam in ("left_wrist", "right_wrist") for arm in ("left", "right")}
        margin = (c["left_wrist", "left"][0] + c["right_wrist", "right"][0]) - (c["left_wrist", "right"][0] + c["right_wrist", "left"][0])
        verdict = "ok" if margin > OK_MARGIN else "swapped" if margin < -OK_MARGIN else "ambiguous"
        own = {"left_wrist": "right" if verdict == "swapped" else "left", "right_wrist": "left" if verdict == "swapped" else "right"}
        lag_w = [c[cam, own[cam]][1] for cam in ("left_wrist", "right_wrist")]
        lag_top = best_corr(sig["top"][sl], (speed["left"] + speed["right"])[sl])[1]
        rows.append(dict(episode=e, frames=n, margin=round(margin, 2), wrists=verdict,
                         lag_top=lag_top, lag_wrist=float(np.mean(lag_w)), rel_lag_top=lag_top - float(np.mean(lag_w))))

    r = pd.DataFrame(rows)
    med = r["rel_lag_top"].median()
    r["lag_flag"] = (r["rel_lag_top"] - med).abs() > LAG_FLAG_FRAMES
    r["rel_lag_top_ms"] = (r["rel_lag_top"] * 1000 / fps).round(0)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)

    print(f"\ndataset: {root}\nepisodes={len(r)} fps={fps:g}")
    print("\nwrist streams:", r["wrists"].value_counts().to_dict())
    print("margin quantiles (min, 10%, 50%, 90%, max):", r["margin"].quantile([0, 0.1, 0.5, 0.9, 1]).round(2).tolist())
    print("\nswapped / ambiguous episodes:")
    print(r[r["wrists"] != "ok"][["episode", "margin", "wrists"]].to_string(index=False))
    print(f"\ntop camera lag relative to wrists: median {med:.1f} frames ({med * 1000 / fps:.0f} ms), "
          f"std {r['rel_lag_top'].std():.1f} frames")
    print(f"episodes deviating more than {LAG_FLAG_FRAMES} frames from the median:")
    print(r[r["lag_flag"]][["episode", "lag_top", "lag_wrist", "rel_lag_top", "rel_lag_top_ms"]].to_string(index=False))
    if args.csv:
        r.to_csv(args.csv, index=False)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    sys.exit(main())
