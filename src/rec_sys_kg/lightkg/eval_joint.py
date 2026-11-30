"""Evaluate LightKG cold-item re-ranking in one warm+cold candidate list.

The existing ``eval_cold`` table ranks only cold tracks. Multiplying all cold
scores by one constant cannot change that ranking. This evaluator instead ranks
the train catalogue and the cold tracks together, then reports recommendation
quality and cold-item exposure. It screens weights on validation by default.

Screen (valid only):
    python -m rec_sys_kg.lightkg.eval_joint --checkpoint CHECKPOINT.pth

After selecting a pair of weights from that validation report, evaluate only
that pair once on test:
    python -m rec_sys_kg.lightkg.eval_joint --mode test --checkpoint CHECKPOINT.pth \
        --model-weight 1 --artist-weight 0.5 --cold-boost 0.25

Scores are standardized per user across the joint candidate set. The artist
signal is log(1 + number of that user's train interactions with the candidate's
artist), also standardized per user. A cold boost adds a constant to cold
candidates after standardization. This makes the weights interpretable as
score offsets, but the candidate set itself follows the project's cold-track
definition and uses evaluation-period information (document this limitation).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .eval_cold import DEFAULT_DATA_DIR, load_files, lightkg_embeddings


def zscore(values: np.ndarray) -> np.ndarray:
    """Standardize one user's candidate scores; return zeros for constant scores."""
    values = np.asarray(values, dtype=np.float64)
    std = values.std()
    if not np.isfinite(std) or std < 1e-12:
        return np.zeros_like(values)
    return (values - values.mean()) / std


def grouped_positions(frame: pd.DataFrame, item_to_pos: dict[str, int]) -> dict[str, np.ndarray]:
    """Map user -> candidate indices for a user/item table."""
    positions = frame["item"].map(item_to_pos)
    if positions.isna().any():
        missing = frame.loc[positions.isna(), "item"].head(5).tolist()
        raise SystemExit(f"Some evaluation items are outside the candidate list: {missing}")
    return {user: group.to_numpy(dtype=np.int64)
            for user, group in positions.groupby(frame["user"], sort=False)}


def make_eval_tables(files: dict, split: str, item_to_pos: dict[str, int]):
    """Build joint warm+cold targets and previously-seen item exclusions."""
    warm = files[split].copy()
    warm["kind"] = "warm"
    cold = files["cold"].loc[files["cold"]["part"] == split, ["user", "item"]].copy()
    cold["kind"] = "cold"
    targets = pd.concat([warm, cold], ignore_index=True)
    all_pos = grouped_positions(targets, item_to_pos)
    warm_pos = grouped_positions(warm[["user", "item"]], item_to_pos)
    cold_pos = grouped_positions(cold[["user", "item"]], item_to_pos)

    history = files["train"]
    if split == "test":
        history = pd.concat([history, files["valid"]], ignore_index=True)
        prior_cold = files["cold"].loc[files["cold"]["part"] == "valid", ["user", "item"]]
        history = pd.concat([history, prior_cold], ignore_index=True)
    excluded = grouped_positions(history[["user", "item"]], item_to_pos)
    return all_pos, warm_pos, cold_pos, excluded


def metric_rows(scores_fn, users: list[str], targets: dict[str, np.ndarray],
                warm_targets: dict[str, np.ndarray], cold_targets: dict[str, np.ndarray],
                excluded: dict[str, np.ndarray], cold_mask: np.ndarray,
                n_candidates: int) -> dict:
    """Compute full-ranking metrics plus per-class recall and cold exposure."""
    ks = (10, 20)
    discounts = {k: 1.0 / np.log2(np.arange(2, k + 2)) for k in ks}
    sums = {f"{metric}@{k}": 0.0 for metric in ("recall", "ndcg", "mrr") for k in ks}
    warm_sums = {k: 0.0 for k in ks}
    cold_sums = {k: 0.0 for k in ks}
    cold_users = 0
    exposure = {k: 0.0 for k in ks}
    for user in users:
        scores = scores_fn(user)
        scores = np.asarray(scores, dtype=np.float64).copy()
        if scores.shape != (n_candidates,):
            raise ValueError(f"Expected {n_candidates} candidate scores; got {scores.shape}")
        if user in excluded:
            scores[excluded[user]] = -np.inf
        top_n = max(ks)
        top = np.argpartition(-scores, top_n - 1)[:top_n]
        top = top[np.argsort(-scores[top], kind="stable")]
        hit = np.isin(top, targets[user])
        for k in ks:
            hits = hit[:k].astype(np.float64)
            sums[f"recall@{k}"] += hits.sum() / len(targets[user])
            ideal = discounts[k][:min(k, len(targets[user]))].sum()
            sums[f"ndcg@{k}"] += np.dot(hits, discounts[k]) / ideal
            where = np.flatnonzero(hits)
            sums[f"mrr@{k}"] += 1.0 / (where[0] + 1) if len(where) else 0.0
            exposure[k] += cold_mask[top[:k]].mean()
        if user in warm_targets:
            for k in ks:
                warm_sums[k] += np.isin(top[:k], warm_targets[user]).sum() / len(warm_targets[user])
        if user in cold_targets:
            cold_users += 1
            for k in ks:
                cold_sums[k] += np.isin(top[:k], cold_targets[user]).sum() / len(cold_targets[user])
    n = len(users)
    row = {"users": n}
    row.update({key: value / n for key, value in sums.items()})
    row.update({f"warm_recall@{k}": warm_sums[k] / max(1, len(warm_targets)) for k in ks})
    row.update({f"cold_recall@{k}": cold_sums[k] / max(1, cold_users) for k in ks})
    row.update({f"cold_exposure@{k}": exposure[k] / n for k in ks})
    row["users_with_cold_positive"] = cold_users
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="LightKG eval checkpoint (.pth)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--device", default="cpu", help="device for LightKG forward pass; CPU is sufficient")
    parser.add_argument("--mode", choices=("screen", "test"), default="screen",
                        help="screen only on valid, or evaluate one already-selected setting on test")
    parser.add_argument("--artist-weight", type=float,
                        help="artist-affinity weight; required in test mode, swept in screen mode when omitted")
    parser.add_argument("--model-weight", type=float,
                        help="LightKG score weight; required in test mode, swept in screen mode when omitted")
    parser.add_argument("--cold-boost", type=float,
                        help="cold-item score offset; required in test mode, swept in screen mode when omitted")
    parser.add_argument("--model-grid", type=float, nargs="+", default=[0.0, 1.0])
    parser.add_argument("--artist-grid", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--cold-grid", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--out", type=Path, help="JSON output path")
    args = parser.parse_args()
    provided = (args.model_weight is not None, args.artist_weight is not None, args.cold_boost is not None)
    if args.mode == "test" and not all(provided):
        parser.error("test mode needs --model-weight, --artist-weight and --cold-boost chosen from valid screening")
    if args.mode == "screen" and any(provided) and not all(provided):
        parser.error("in screen mode provide all three weights for one valid run, or omit all three to sweep")
    if all(provided) and args.model_weight == 0 and args.artist_weight == 0:
        parser.error("at least one of --model-weight and --artist-weight must be nonzero")

    data_dir = args.data_dir.expanduser().resolve()
    files = load_files(data_dir)
    checkpoint = args.checkpoint.expanduser().resolve()
    dataset, user_emb, entity_emb, config = lightkg_embeddings(checkpoint, data_dir, args.device)

    warm_items = sorted(files["train"]["item"].unique().tolist())
    cold_items = list(files["cold_tracks"])
    if set(warm_items) & set(cold_items):
        raise SystemExit("A cold track is also present in the train item catalog")
    candidates = warm_items + cold_items
    item_to_pos = {item: i for i, item in enumerate(candidates)}
    cold_mask = np.arange(len(candidates)) >= len(warm_items)

    warm_ids = dataset.token2id(dataset.iid_field, warm_items)
    warm_entity_ids = dataset.token2id(dataset.entity_field, warm_items)
    if not np.array_equal(warm_ids, warm_entity_ids):
        raise SystemExit("Linked warm item IDs differ from entity IDs; candidate scores would be misaligned")
    cold_ids = dataset.token2id(dataset.entity_field, cold_items)
    if np.any(cold_ids < dataset.item_num):
        raise SystemExit("A cold candidate was mapped into the warm item catalog")
    candidate_entity_ids = np.concatenate([warm_entity_ids, cold_ids])
    candidate_embeddings = entity_emb[candidate_entity_ids]

    artist_of = files["artist_of"]
    candidate_artists = artist_of.reindex(candidates)
    if candidate_artists.isna().any():
        raise SystemExit("A warm or cold candidate has no performed_by artist in the KG")
    candidate_artists = candidate_artists.to_numpy()
    train_artist = files["train"].assign(artist=files["train"]["item"].map(artist_of))
    user_artist = train_artist.groupby(["user", "artist"]).size()
    artist_counts: dict[str, dict[str, int]] = {}
    for (user, artist), count in user_artist.items():
        artist_counts.setdefault(user, {})[artist] = int(count)

    target_tables = make_eval_tables(files, "valid" if args.mode == "screen" else "test", item_to_pos)
    all_pos, warm_pos, cold_pos, excluded = target_tables
    users = sorted(all_pos)
    token_users = dataset.token2id(dataset.uid_field, users)
    user_index = dict(zip(users, token_users))
    weights = ([(args.model_weight, args.artist_weight, args.cold_boost)] if args.model_weight is not None else
               [(m, a, b) for m in args.model_grid for a in args.artist_grid for b in args.cold_grid
                if m != 0 or a != 0])
    tie_break = np.random.default_rng(2020).random(len(candidates)) * 1e-10

    def standardized_components(user: str):
        uvec = user_emb[user_index[user]]
        model_score = zscore(candidate_embeddings @ uvec)
        counts = artist_counts.get(user, {})
        affinity = np.fromiter((np.log1p(counts.get(artist, 0)) for artist in candidate_artists),
                               dtype=np.float64, count=len(candidates))
        return model_score, zscore(affinity)

    rows = []
    for model_weight, artist_weight, cold_boost in weights:
        cache = {}

        def score_fn(user, m=model_weight, a=artist_weight, b=cold_boost):
            if user not in cache:
                cache[user] = standardized_components(user)
            model_score, affinity = cache[user]
            return m * model_score + a * affinity + b * cold_mask + tie_break

        row = metric_rows(score_fn, users, all_pos, warm_pos, cold_pos, excluded, cold_mask, len(candidates))
        row.update(model_weight=model_weight, artist_weight=artist_weight, cold_boost=cold_boost)
        rows.append(row)

    rows.sort(key=lambda r: (r["ndcg@10"], r["cold_recall@10"], -r["cold_boost"]), reverse=True)
    split = "valid" if args.mode == "screen" else "test"
    report = {
        "mode": args.mode,
        "split": split,
        "selection_metric": "ndcg@10 on valid; inspect cold_recall and cold_exposure tradeoff",
        "checkpoint": str(checkpoint),
        "model": config["model"],
        "data_dir": str(data_dir),
        "candidate_count": len(candidates),
        "warm_candidate_count": len(warm_items),
        "cold_candidate_count": len(cold_items),
        "users": len(users),
        "command": sys.argv,
        "results": rows,
        "limitation": "Cold candidate membership is based on the project's post-t1 evaluation definition.",
    }
    if args.mode == "screen":
        out = args.out or Path("runs/cold_hybrid/screen_valid.json")
    else:
        out = args.out or Path("runs/cold_hybrid/test_selected.json")
    out = out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Joint ranking {split}: {len(warm_items):,} warm + {len(cold_items):,} cold candidates")
    print("model_w  artist_w  cold_b  NDCG@10  warmR@10  coldR@10  coldExp@10  NDCG@20  coldR@20  coldExp@20")
    for r in rows:
        print(f"{r['model_weight']:7.2f}  {r['artist_weight']:8.2f}  {r['cold_boost']:6.2f}  {r['ndcg@10']:7.4f}  "
              f"{r['warm_recall@10']:8.4f}  {r['cold_recall@10']:8.4f}  {r['cold_exposure@10']:10.4f}  "
              f"{r['ndcg@20']:7.4f}  {r['cold_recall@20']:8.4f}  {r['cold_exposure@20']:10.4f}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
