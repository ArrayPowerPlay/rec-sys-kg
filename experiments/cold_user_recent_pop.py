"""Recent-popularity baseline for the cold-user fold.

The cold-user table (``eval_cold_user_lightkg.py``) compares fold-in against Pop
counted on the *whole* train of the seen users. The serving policy uses Pop on
the latest 20% of interactions, so this script measures that variant on the same
fold, with the same users, candidates, history exclusion (protocol P2),
metric code and tie-breaking. It needs no model and no GPU.

It also recomputes Pop on the whole train as a sanity check: that row should agree
with ``docs/results/EXPERIMENT_RESULTS.md`` section 4 to within 0.0004 (random
tie-breaking), which indicates the locally rebuilt fold matches the server's.

Usage (repo root):
    uv run python scripts/prepare_cold_user_fold.py --split-seed 2026   # once
    PYTHONPATH=src uv run python experiments/cold_user_recent_pop.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pop_baselines import popularity_scores
from rec_sys_kg.lightkg.eval_cold_user_lightkg import metrics_with_tie_seeds, read_events, target_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_K = 20  # the K selected on valid; it only fixes which users are evaluated
VARIANTS = {"pop_all_train": 1.0, "pop_last_20pct_inter": 0.20}


def main() -> None:
    """Score both Pop variants on valid and test of the fold and write a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fold", type=Path, default=PROJECT_ROOT / "data/processed/cold_user/fold_2026")
    parser.add_argument("--tie-seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "experiments/results/cold_user_recent_pop.json")
    args = parser.parse_args()

    train = read_events(args.fold / "lastfm1k" / "lastfm1k.train.inter")
    holdout = {split: read_events(args.fold / "evaluation" / f"holdout_{split}.tsv")
               for split in ("train", "valid", "test")}
    candidates = sorted(set(train["item_id:token"]))
    window = train.rename(columns={"item_id:token": "item", "timestamp:float": "ts"})

    report: dict = {"fold": args.fold.name, "catalog_items": len(candidates), "variants": {}}
    for name, fraction in VARIANTS.items():
        scores = popularity_scores(window, pd.Index(candidates), "inter", fraction)
        report["variants"][name] = {}
        for split in ("valid", "test"):
            history = holdout["train"] if split == "valid" else pd.concat([holdout["train"], holdout["valid"]])
            users, positives, excluded, _ = target_data(holdout[split], history, candidates, PROFILE_K)
            result = metrics_with_tie_seeds({u: np.asarray(scores) for u in users}, users, positives,
                                            excluded, len(candidates), args.tie_seeds)
            report["variants"][name][split] = result
            print(f"{name:22s} {split:5s} users={result['users']} "
                  + " ".join(f"{k}={result[k]:.4f}" for k in
                             ("ndcg@10", "recall@10", "ndcg@20", "recall@20", "mrr@10")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
