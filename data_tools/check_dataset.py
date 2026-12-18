"""Read-only quality check for a local LeRobot v3 dataset: ranks episodes for manual review.

Usage:
    python check_dataset.py [dataset_root]

Default root: ~/.cache/huggingface/lerobot/wolfL/bimanual_block_stacking

It reads only the tabular data (no video decoding) and never modifies the dataset.
The ranking is a review queue, not an accept/reject gate: look at flagged episodes
(`lerobot-dataset-viz`) before deleting anything.

Metrics (per episode, from the `action` and `observation.state` columns):
  length_s      episode duration
  idle_lead_s   stillness at the start (dead time before the task)
  idle_trail_s  stillness at the end
  longest_pause longest stall in the middle (seconds)
  jerk          roughness of the arm motion (RMS of 2nd difference, range-normalised)
  grip_flips_s  gripper open/close transitions per second (chatter / hesitation)
  track_err     mean |action - state| over arm joints (robot not reaching the command)
Each metric is turned into a robust z-score against the other episodes; `score` is the
worst one. Gripper joints are excluded from motion metrics (indices ending in 5 per arm).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path.home() / ".cache/huggingface/lerobot/wolfL/bimanual_block_stacking"
FLAG_Z = 2.5
MOVING_FRAC = 0.05  # a frame is "still" when speed < 5% of the episode's 90th-percentile speed


def load(root: Path) -> tuple[pd.DataFrame, float]:
    import json

    info = json.loads((root / "meta/info.json").read_text())
    files = sorted((root / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True), float(info["fps"])


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def episode_metrics(ep: pd.DataFrame, fps: float, rng: np.ndarray, gripper_idx: list[int]) -> dict:
    a = np.stack(ep["action"].to_numpy()).astype(float)
    s = np.stack(ep["observation.state"].to_numpy()).astype(float)
    arm = [i for i in range(a.shape[1]) if i not in gripper_idx]
    an = a[:, arm] / rng[arm]

    speed = np.linalg.norm(np.diff(an, axis=0), axis=1) * fps
    thr = MOVING_FRAC * np.percentile(speed, 90) if len(speed) else 0
    still = speed < max(thr, 1e-9)
    moving_idx = np.where(~still)[0]
    lead = (moving_idx[0] if len(moving_idx) else len(still)) / fps
    trail = (len(still) - 1 - moving_idx[-1] if len(moving_idx) else len(still)) / fps
    inner = still[moving_idx[0] : moving_idx[-1] + 1] if len(moving_idx) else still
    pause = longest_run(inner) / fps

    jerk = float(np.sqrt(np.mean(np.diff(an, n=2, axis=0) ** 2))) * fps**2 if len(an) > 3 else 0.0

    flips = 0
    for g in gripper_idx:
        gv = a[:, g]
        mid = (gv.max() + gv.min()) / 2
        hyst = 0.1 * (gv.max() - gv.min())
        state, count = gv[0] > mid, 0
        for v in gv:
            if state and v < mid - hyst:
                state, count = False, count + 1
            elif not state and v > mid + hyst:
                state, count = True, count + 1
        flips += count
    track = float(np.mean(np.abs(a[:, arm] - s[:, arm]) / rng[arm]))

    return dict(
        length_s=len(ep) / fps,
        idle_lead_s=lead,
        idle_trail_s=trail,
        longest_pause_s=pause,
        jerk=jerk,
        grip_flips_s=flips / (len(ep) / fps),
        track_err=track,
    )


def robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    return (x - med) / mad if mad > 0 else x * 0


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    df, fps = load(root)
    dim = len(df["action"].iloc[0])
    gripper_idx = [i for i in range(dim) if i % 6 == 5]  # 6 joints per arm, gripper last
    allact = np.stack(df["action"].to_numpy()).astype(float)
    rng = np.maximum(allact.max(0) - allact.min(0), 1e-6)

    rows, integrity = [], []
    for idx, ep in df.groupby("episode_index"):
        fi = ep["frame_index"].to_numpy()
        bad = (np.diff(fi) != 1).sum() + int(
            np.isnan(np.stack(ep["action"].to_numpy()).astype(float)).any()
        )
        if bad or len(ep) < fps:
            integrity.append((idx, int(bad), len(ep)))
        rows.append({"episode": idx, **episode_metrics(ep, fps, rng, gripper_idx)})
    m = pd.DataFrame(rows).set_index("episode")

    z = pd.DataFrame(index=m.index)
    z["length_s"] = robust_z(m["length_s"]).abs()
    for c in ["idle_lead_s", "idle_trail_s", "longest_pause_s", "jerk", "grip_flips_s", "track_err"]:
        z[c] = robust_z(m[c]).clip(lower=0)  # only "too much" is bad
    m["score"] = z.max(axis=1)
    m["worst"] = z.idxmax(axis=1)

    print(f"dataset: {root}\nepisodes={len(m)} fps={fps:g} frames={len(df)}")
    print(f"length_s median={m.length_s.median():.1f}  min={m.length_s.min():.1f}  max={m.length_s.max():.1f}")
    print(f"\nintegrity problems (frame gaps / NaN / <1 s): {integrity or 'none'}")
    flagged = m[m.score >= FLAG_Z].sort_values("score", ascending=False)
    print(f"\nepisodes to review (score >= {FLAG_Z}): {len(flagged)} of {len(m)}")
    cols = ["score", "worst", "length_s", "idle_lead_s", "idle_trail_s", "longest_pause_s", "grip_flips_s"]
    print(flagged[cols].round(2).to_string())
    print("\nmedian per metric:\n" + m.drop(columns=["score", "worst"]).median().round(3).to_string())


if __name__ == "__main__":
    main()
