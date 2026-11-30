"""User-disjoint cold-start baselines for Last.fm-1K.

This evaluates recommendations for users excluded entirely from the fold's
training interactions. It measures two realistic fallbacks:

* no profile (K=0): popularity from the other users' train interactions;
* K-shot profile: rank warm-catalog tracks by the user's artist affinity from
  the first K known interactions in their history.

The catalog is built only from non-held-out users' train interactions. Held-out
users' train rows are used only as the explicitly revealed K-item profile; the
remaining rows never contribute to popularity or candidate creation. Validation
and test targets are restricted to this fold catalog, so this is cold-user with
a warm item catalog, not simultaneous cold-user/cold-item evaluation.

Run from the repository root in an environment with numpy and pandas:
    python -m rec_sys_kg.lightkg.eval_cold_user --split valid
After reviewing the fixed K-shot results on valid, report test once:
    python -m rec_sys_kg.lightkg.eval_cold_user --split test

This script evaluates non-neural baselines only. A LightKG cold-user result
requires retraining without held-out users and an inductive profile-to-user
embedding method; the existing base checkpoints have already seen all users.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .eval_cold import DEFAULT_DATA_DIR, PROJECT_ROOT, load_files, mean_over_seeds, rank_metrics


def read_timed_inter(path: Path) -> pd.DataFrame:
    """Read an atomic RecBole interaction file with its first-listen timestamp."""
    frame = pd.read_csv(path, sep="\t", usecols=[0, 1, 3], dtype=str)
    frame.columns = ["user", "item", "timestamp"]
    frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="raise")
    return frame


def choose_holdout_users(users: list[str], fraction: float, seed: int) -> list[str]:
    """Return a deterministic user-level holdout shared by valid and test."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("holdout fraction must be strictly between 0 and 1")
    n = max(1, min(len(users) - 1, round(len(users) * fraction)))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.asarray(users, dtype=object), size=n, replace=False).tolist())


def positions_by_user(frame: pd.DataFrame, item_to_pos: dict[str, int]) -> dict[str, np.ndarray]:
    """Map user -> candidate positions, failing if an item is outside the fold catalog."""
    pos = frame["item"].map(item_to_pos)
    if pos.isna().any():
        raise ValueError("Internal error: targets/profile were not restricted to the fold catalog")
    return {u: g.to_numpy(dtype=np.int64) for u, g in pos.groupby(frame["user"], sort=False)}


def make_profile(history: pd.DataFrame, users: list[str], candidates: set[str], k: int) -> dict[str, list[str]]:
    """Take each held-out user's first K interactions whose items are in fold catalog."""
    known = history[history["user"].isin(users) & history["item"].isin(candidates)]
    known = known.sort_values(["user", "timestamp", "item"], kind="stable")
    return {u: g["item"].head(k).tolist() for u, g in known.groupby("user", sort=False)} if k else {}


def evaluate_split(files: dict, data_dir: Path, split: str, heldout: list[str],
                   profile_sizes: list[int], tie_seeds: int) -> dict:
    """Evaluate popularity and K-shot artist affinity on a user-disjoint fold."""
    train_path = data_dir / "lastfm1k.train.inter"
    valid_path = data_dir / "lastfm1k.valid.inter"
    test_path = data_dir / "lastfm1k.test.inter"
    train_timed = read_timed_inter(train_path)
    valid_timed = read_timed_inter(valid_path)
    test_timed = read_timed_inter(test_path)

    heldout_set = set(heldout)
    fold_train = files["train"][~files["train"]["user"].isin(heldout_set)].copy()
    catalog = sorted(fold_train["item"].unique().tolist())
    item_to_pos = {item: i for i, item in enumerate(catalog)}
    if len(catalog) <= 20:
        raise SystemExit(f"Fold catalog has only {len(catalog)} items; cannot rank top-20")

    target = files[split]
    target = target[target["user"].isin(heldout_set) & target["item"].isin(item_to_pos)].copy()
    if target.empty:
        raise SystemExit(f"No {split} targets remain in the held-out users' fold catalog")
    positives = positions_by_user(target, item_to_pos)
    users = sorted(positives)

    artist_of = files["artist_of"]
    missing_artist = [item for item in catalog if item not in artist_of.index]
    if missing_artist:
        raise SystemExit(f"{len(missing_artist)} fold-catalog items lack performed_by edges")
    candidate_artist = artist_of.reindex(catalog).to_numpy()
    artist_to_positions: dict[str, np.ndarray] = {}
    for artist in pd.unique(candidate_artist):
        artist_to_positions[artist] = np.flatnonzero(candidate_artist == artist)

    popularity = fold_train["item"].value_counts().reindex(catalog, fill_value=0).to_numpy(dtype=np.float64)
    histories = train_timed if split == "valid" else pd.concat([train_timed, valid_timed], ignore_index=True)
    histories = histories[histories["user"].isin(heldout_set)]
    history_item_count = histories[histories["item"].isin(item_to_pos)].groupby("user").size()
    n_eligible = int((history_item_count.reindex(users, fill_value=0) > 0).sum())

    results: dict[str, dict] = {}
    # The zero-profile case has no user-specific information: use only fold-train popularity.
    pop_runs = []
    for seed in range(tie_seeds):
        noise = np.random.default_rng(seed).random(len(catalog)) * 1e-10
        pop_runs.append(rank_metrics(lambda _u, s=popularity + noise: s, users, positives, {}, len(catalog)))
    results["popularity_k0"] = mean_over_seeds(pop_runs)

    for k in profile_sizes:
        if k <= 0:
            continue
        profiles = make_profile(histories, heldout, set(catalog), k)
        artist_scores: dict[str, np.ndarray] = {}
        for user in users:
            counts: dict[str, int] = {}
            for item in profiles.get(user, []):
                artist = artist_of[item]
                counts[artist] = counts.get(artist, 0) + 1
            scores = np.zeros(len(catalog), dtype=np.float64)
            for artist, count in counts.items():
                scores[artist_to_positions[artist]] = np.log1p(count)
            artist_scores[user] = scores

        excluded = positions_by_user(
            pd.DataFrame([(u, item) for u, items in profiles.items() for item in items],
                         columns=["user", "item"]), item_to_pos
        ) if profiles else {}
        runs = []
        for seed in range(tie_seeds):
            noise = np.random.default_rng(seed).random(len(catalog)) * 1e-10
            runs.append(rank_metrics(lambda u, s=artist_scores, nz=noise: s[u] + nz,
                                     users, positives, excluded, len(catalog)))
        row = mean_over_seeds(runs)
        row["profile_k"] = k
        row["profile_users"] = sum(bool(profiles.get(u)) for u in users)
        row["mean_profile_items"] = float(np.mean([len(profiles.get(u, [])) for u in users]))
        results[f"artist_affinity_k{k}"] = row

    total_target_rows = int(len(files[split][files[split]["user"].isin(heldout_set)]))
    retained_target_rows = int(len(target))
    return {
        "split": split,
        "heldout_users": len(heldout),
        "users_with_retained_targets": len(users),
        "users_with_known_profile_history": n_eligible,
        "fold_train_users": int(fold_train["user"].nunique()),
        "fold_catalog_items": len(catalog),
        "target_rows_before_catalog_filter": total_target_rows,
        "target_rows_in_fold_catalog": retained_target_rows,
        "target_catalog_coverage": retained_target_rows / total_target_rows if total_target_rows else 0.0,
        "candidate_protocol": "warm fold catalog only; held-out users are excluded from fold train",
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--holdout-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--profile-sizes", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--tie-seeds", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.tie_seeds < 1 or any(k < 1 for k in args.profile_sizes):
        parser.error("tie-seeds must be positive and profile sizes must be at least 1")

    data_dir = args.data_dir.expanduser().resolve()
    files = load_files(data_dir)
    train_users = sorted(files["train"]["user"].unique().tolist())
    heldout = choose_holdout_users(train_users, args.holdout_frac, args.seed)
    report = {
        "split": args.split,
        "command": sys.argv,
        "data_dir": str(data_dir),
        "holdout_fraction": args.holdout_frac,
        "holdout_seed": args.seed,
        "profile_sizes": args.profile_sizes,
        "tie_seeds": args.tie_seeds,
        "methodology": "User-disjoint fold. Candidate catalog and popularity use non-held-out train users only. "
                       "User affinity uses only the first K known-profile tracks. Targets outside the fold "
                       "catalog are omitted and their coverage is reported.",
        "result": evaluate_split(files, data_dir, args.split, heldout, args.profile_sizes, args.tie_seeds),
    }
    out = args.out or PROJECT_ROOT / "runs" / "cold_user" / f"cold_user_{args.split}.json"
    out = out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    result = report["result"]
    print(f"COLD-USER {args.split}: holdout={result['heldout_users']} users, "
          f"fold catalog={result['fold_catalog_items']:,} items, "
          f"target coverage={result['target_catalog_coverage']:.1%} "
          f"({result['target_rows_in_fold_catalog']:,}/{result['target_rows_before_catalog_filter']:,} pairs)")
    print("method                    users  NDCG@10  Recall@10  NDCG@20  Recall@20")
    for name, row in result["results"].items():
        print(f"{name:25s} {row['users']:5d}  {row['ndcg@10']:7.4f}  {row['recall@10']:9.4f}  "
              f"{row['ndcg@20']:7.4f}  {row['recall@20']:9.4f}")
        if name.startswith("artist_affinity_"):
            print(f"  profile users={row['profile_users']}, mean observed items={row['mean_profile_items']:.1f}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
