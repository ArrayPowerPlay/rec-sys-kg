"""Popularity baselines on the RecBole files, computed outside RecBole.

Purpose: keep the "recent popularity" baseline reproducible. RecBole's `Pop`
only counts the whole train split; Last.fm listening drifts over time, so a
popularity score computed on the *end* of train is a much stronger baseline
(see docs/EXPERIMENT_RESULTS.md section 3). This script scores every item by
its number of train interactions inside a time window, then evaluates exactly
like RecBole's full ranking:

* evaluated users = users with >= 1 positive in the split (RecBole evaluates
  valid and test independently, so the two user sets differ);
* items the user already has in earlier splits are excluded from the ranking
  (valid: train items; test: train + valid items);
* Recall@K = hits / #positives, NDCG@K with IDCG over min(K, #positives),
  MRR@K = 1 / rank of the first hit (0 if none); all averaged over users.

Only the train split is used to compute scores (no leakage). Ties in the score
are broken by item order in the file (stable sort); with K <= 20 and tens of
thousands of scored items this does not change the result.

Usage (root project environment, no GPU needed, ~10 seconds):
    uv run python experiments/pop_baselines.py
    uv run python experiments/pop_baselines.py --data-dir data/processed/lastfm1k --out experiments/results/pop_baselines.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "lastfm1k"
DEFAULT_OUT = PROJECT_ROOT / "experiments" / "results" / "pop_baselines.json"
TOPK = (10, 20)

# Name -> (window kind, fraction kept at the end of train). 1.0 is RecBole's plain Pop.
# "inter": the last fraction of train *interactions* (timestamp quantile); this is
#   the definition behind the numbers first recorded in docs/EXPERIMENT_RESULTS.md.
# "time": the last fraction of the train *time span* (first to last train timestamp).
WINDOWS = {
    "pop_all_train": ("inter", 1.0),
    "pop_last_20pct_inter": ("inter", 0.20),
    "pop_last_5pct_inter": ("inter", 0.05),
    "pop_last_20pct_time": ("time", 0.20),
}


def read_inter(path: Path) -> pd.DataFrame:
    """Read a RecBole atomic .inter file and return columns user, item, ts."""
    frame = pd.read_csv(path, sep="\t", usecols=[0, 1, 3], dtype={0: str, 1: str})
    frame.columns = ["user", "item", "ts"]
    return frame


def popularity_scores(train: pd.DataFrame, items: pd.Index, kind: str, fraction: float) -> np.ndarray:
    """Count train interactions per item inside a window at the end of train.

    Args:
        train: train interactions (user, item, ts).
        items: catalogue order; the returned array is aligned to it.
        kind: "inter" keeps the last `fraction` of interactions (timestamp
            quantile), "time" keeps the last `fraction` of the time span.
        fraction: share kept at the end (1.0 = all of train).

    Returns:
        float array of counts, one per item in `items`.
    """
    if kind == "inter":
        cutoff = train["ts"].quantile(1.0 - fraction)
    else:
        start, end = train["ts"].min(), train["ts"].max()
        cutoff = end - fraction * (end - start)
    window = train[train["ts"] >= cutoff] if fraction < 1.0 else train
    counts = window["item"].value_counts()
    return counts.reindex(items, fill_value=0).to_numpy(dtype=float)


def evaluate(scores: np.ndarray, items: pd.Index, history: pd.DataFrame, target: pd.DataFrame) -> dict:
    """Full-ranking Recall/NDCG/MRR@K of one global score vector, RecBole style.

    Args:
        scores: one score per item (aligned with `items`); higher ranks first.
        items: catalogue order.
        history: interactions to exclude from each user's ranking (earlier splits).
        target: positives of the evaluated split.

    Returns:
        dict with `users` and metric@K values (floats).
    """
    position = pd.Series(np.arange(len(items)), index=items)
    order = np.argsort(-scores, kind="stable")  # item positions, best first
    seen_by_user = history.groupby("user")["item"].apply(lambda s: set(position[s].to_numpy()))
    sums = {f"{m}@{k}": 0.0 for m in ("recall", "ndcg", "mrr") for k in TOPK}
    users = 0
    max_k = max(TOPK)
    for user, positives in target.groupby("user")["item"]:
        pos = set(position[positives].to_numpy())
        seen = seen_by_user.get(user, set())
        ranked = []
        for idx in order:  # walk the global order, skipping already-seen items
            if idx not in seen:
                ranked.append(idx)
                if len(ranked) == max_k:
                    break
        hits = np.array([idx in pos for idx in ranked], dtype=float)
        users += 1
        for k in TOPK:
            h = hits[:k]
            sums[f"recall@{k}"] += h.sum() / len(pos)
            discounts = 1.0 / np.log2(np.arange(2, k + 2))
            idcg = discounts[: min(k, len(pos))].sum()
            sums[f"ndcg@{k}"] += (h * discounts).sum() / idcg
            first = np.flatnonzero(h)
            sums[f"mrr@{k}"] += 1.0 / (first[0] + 1) if len(first) else 0.0
    return {"users": users, **{key: round(value / users, 4) for key, value in sums.items()}}


def main() -> None:
    """Compute every popularity variant on valid and test and write a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    train = read_inter(args.data_dir / "lastfm1k.train.inter")
    valid = read_inter(args.data_dir / "lastfm1k.valid.inter")
    test = read_inter(args.data_dir / "lastfm1k.test.inter")
    items = pd.Index(pd.concat([train["item"], valid["item"], test["item"]]).unique())

    data_dir = args.data_dir.resolve()
    shown = data_dir.relative_to(PROJECT_ROOT) if data_dir.is_relative_to(PROJECT_ROOT) else data_dir
    report = {"data_dir": str(shown), "num_items": len(items), "variants": {}}
    for name, (kind, fraction) in WINDOWS.items():
        scores = popularity_scores(train, items, kind, fraction)
        report["variants"][name] = {
            "window": kind,
            "fraction": fraction,
            "valid": evaluate(scores, items, train, valid),
            "test": evaluate(scores, items, pd.concat([train, valid]), test),
        }
        v, t = report["variants"][name]["valid"], report["variants"][name]["test"]
        print(f"{name:22s} valid NDCG@10={v['ndcg@10']:.4f} (users {v['users']})  "
              f"test NDCG@10={t['ndcg@10']:.4f} (users {t['users']})", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
