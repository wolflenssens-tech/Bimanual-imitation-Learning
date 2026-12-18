"""Evaluate the trained reward classifier per episode (read-only; nothing is written or uploaded).

Plan step 1 (PLAN-draft-bimanual-hilserl.md): is the classifier reliable on stacks AND on fails, and which
success_threshold to use.

CAVEAT: the classifier was trained on ALL episodes of wolfL/bimanual_classifier (no held-out split), so numbers
on that dataset are optimistic. For a fair test, evaluate on episodes recorded AFTER training (label them first).

Run (venv active, 128x128 dataset available locally):
  python evaluate_classifier.py --model wolfL/bimanual_reward_classifier --dataset wolfL/bimanual_classifier
  python evaluate_classifier.py ... --stride 3 --episodes 0,1,2,204,205   (faster / subset)
"""
import argparse
from pathlib import Path

import numpy as np

THRESHOLDS = (0.5, 0.7, 0.9)
LAST_N = 10


def summarize(per_episode, label):
    """per_episode: list of (episode_index, probs[np.ndarray], rewards[np.ndarray]). Pure function."""
    rows, n_succ, n_fail = [], 0, 0
    hits = {t: 0 for t in THRESHOLDS}   # success episodes with a detection in the last N frames
    fps = {t: 0 for t in THRESHOLDS}    # fail episodes with any frame above threshold
    early = {t: 0 for t in THRESHOLDS}  # success episodes firing before the last N frames (too early)
    for ep, p, r in per_episode:
        is_succ = r.sum() > 0
        tail = p[-LAST_N:]
        head = p[:-LAST_N] if is_succ else p
        rows.append((ep, "success" if is_succ else "fail", len(p), float(tail.max()), float(head.max()) if len(head) else 0.0))
        if is_succ:
            n_succ += 1
        else:
            n_fail += 1
        for t in THRESHOLDS:
            if is_succ:
                hits[t] += int(tail.max() > t)
                early[t] += int(len(head) > 0 and head.max() > t)
            else:
                fps[t] += int(p.max() > t)
    print(f"\n{label}: {n_succ} success episodes, {n_fail} fail episodes")
    print(f"{'thr':>5} {'success detected in last 10':>28} {'success fired too early':>25} {'fail false-positive':>21}")
    for t in THRESHOLDS:
        print(f"{t:>5} {hits[t]:>14}/{n_succ:<13} {early[t]:>12}/{n_succ:<12} {fps[t]:>10}/{n_fail:<10}")
    worst = sorted([r for r in rows if r[1] == "success"], key=lambda r: r[3])[:5]
    print("lowest tail prob (success):", [(r[0], round(r[3], 2)) for r in worst])
    worst = sorted([r for r in rows if r[1] == "fail"], key=lambda r: -r[4])[:5]
    print("highest prob (fail):", [(r[0], round(r[4], 2)) for r in worst])
    return rows


def main():
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.rewards.classifier.modeling_classifier import Classifier
    from lerobot.utils.constants import REWARD

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hub repo id or local path of the trained classifier")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--episodes", default="all", help="comma list of episode indices, or 'all'")
    ap.add_argument("--stride", type=int, default=1, help="evaluate every Nth frame (the last 10 are always kept)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    root = Path(a.root) if a.root else Path.home() / ".cache/huggingface/lerobot" / a.dataset
    ds = LeRobotDataset(a.dataset, root=root)
    model = Classifier.from_pretrained(a.model).to(a.device).eval()
    keys = [k for k in model.config.input_features if k.startswith("observation.image")]
    stats = {k: (torch.as_tensor(ds.meta.stats[k]["mean"]).float().to(a.device),
                 torch.as_tensor(ds.meta.stats[k]["std"]).float().to(a.device)) for k in keys}

    eps = ds.meta.episodes
    ep_list = range(ds.meta.total_episodes) if a.episodes == "all" else [int(x) for x in a.episodes.split(",")]
    results = []
    for ep in ep_list:
        lo, hi = eps["dataset_from_index"][ep], eps["dataset_to_index"][ep]
        idx = sorted(set(range(lo, hi, a.stride)) | set(range(max(lo, hi - LAST_N), hi)))
        probs, rewards = [], []
        for s in range(0, len(idx), a.batch):
            items = [ds[i] for i in idx[s:s + a.batch]]
            xs = []
            for k in keys:
                x = torch.stack([it[k] for it in items]).to(a.device)
                m, sd = stats[k]
                xs.append((x - m) / (sd + 1e-8))  # same MEAN_STD normalisation as the training preprocessor
            with torch.no_grad():
                probs.append(model.predict(xs).probabilities.float().cpu().numpy())
            rewards.extend(float(it[REWARD]) for it in items)
        results.append((ep, np.concatenate(probs), np.asarray(rewards)))
        print(f"episode {ep}: len={len(idx)} max_prob_tail={results[-1][1][-LAST_N:].max():.2f}", flush=True)
    summarize(results, f"{a.dataset} (TRAINING data if the classifier was trained on it)")


if __name__ == "__main__":
    main()
