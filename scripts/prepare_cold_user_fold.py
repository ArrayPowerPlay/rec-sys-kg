"""Prepare a stratified, user-disjoint LightKG cold-user fold.

The model directory contains only seen users and a catalog built from those
users' train interactions. Holdout interactions are written to a separate
evaluation directory and must never be passed to RecBole training.

Example (from the repository root):
    uv run python scripts/prepare_cold_user_fold.py --split-seed 2026

This operates on the already processed eval dataset. Thus the eligible cohort
is the 884 users retained by the project's original train K-core; it does not
claim to measure cold-start for all 992 raw users.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "processed" / "lastfm1k"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "cold_user"
INTER_FIELDS = ["user_id:token", "item_id:token", "rating:float", "timestamp:float"]
KG_FIELDS = ["head_id:token", "relation_id:token", "tail_id:token"]
LINK_FIELDS = ["item_id:token", "entity_id:token"]


def read_inter(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", dtype={"user_id:token": str, "item_id:token": str})
    expected = INTER_FIELDS
    if list(frame.columns) != expected:
        raise ValueError(f"Unexpected .inter schema in {path}: {list(frame.columns)}")
    frame["timestamp:float"] = pd.to_numeric(frame["timestamp:float"], errors="raise")
    return frame


def stratified_holdout(train: pd.DataFrame, fraction: float, seed: int, strata: int) -> list[str]:
    counts = train.groupby("user_id:token", sort=True).size().rename("train_interactions")
    ordered = counts.sort_values(kind="stable").index.to_numpy(dtype=object)
    groups = [g for g in np.array_split(ordered, min(strata, len(ordered))) if len(g)]
    target = int(round(len(ordered) * fraction))
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    allocations = [int(round(len(group) * fraction)) for group in groups]
    # Correct rounding so the fold has exactly round(n * fraction) holdout users.
    while sum(allocations) < target:
        i = max(range(len(groups)), key=lambda j: len(groups[j]) * fraction - allocations[j])
        if allocations[i] >= len(groups[i]):
            break
        allocations[i] += 1
    while sum(allocations) > target:
        i = max(range(len(groups)), key=lambda j: allocations[j] - len(groups[j]) * fraction)
        if allocations[i] <= 0:
            break
        allocations[i] -= 1
    for group, n in zip(groups, allocations):
        if n:
            chosen.extend(rng.choice(group, size=n, replace=False).tolist())
    return sorted(str(u) for u in chosen)


def sha256_lines(values: list[str]) -> str:
    payload = "\n".join(values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_tsv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, sep="\t", index=False, lineterminator="\n")


def prepare(source: Path, output_root: Path, fraction: float, seed: int, strata: int) -> Path:
    source = source.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    source_files = {
        split: source / f"lastfm1k.{split}.inter"
        for split in ("train", "valid", "test")
    }
    source_files.update({
        "kg": source / "lastfm1k.kg",
        "link": source / "lastfm1k.link",
    })
    missing = [str(path) for path in source_files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing processed eval files:\n  " + "\n  ".join(missing))
    if output_root.exists():
        raise FileExistsError(f"Output already exists; choose a new path: {output_root}")

    train = read_inter(source_files["train"])
    valid = read_inter(source_files["valid"])
    test = read_inter(source_files["test"])
    heldout = stratified_holdout(train, fraction, seed, strata)
    heldout_set = set(heldout)
    train_users = set(train["user_id:token"])
    seen = train_users - heldout_set
    if not heldout or not seen:
        raise ValueError("Holdout split must leave both holdout and seen users")

    model_train = train[train["user_id:token"].isin(seen)].copy()
    catalog = set(model_train["item_id:token"])
    if not catalog:
        raise ValueError("Seen-user train produced an empty item catalog")
    model_splits = {
        "train": model_train,
        "valid": valid[valid["user_id:token"].isin(seen)
                        & valid["item_id:token"].isin(catalog)].copy(),
        "test": test[test["user_id:token"].isin(seen)
                      & test["item_id:token"].isin(catalog)].copy(),
    }
    holdout_splits = {
        "train": train[train["user_id:token"].isin(heldout_set)].copy(),
        "valid": valid[valid["user_id:token"].isin(heldout_set)].copy(),
        "test": test[test["user_id:token"].isin(heldout_set)].copy(),
    }

    kg = pd.read_csv(source_files["kg"], sep="\t", dtype=str)
    if list(kg.columns) != KG_FIELDS:
        raise ValueError(f"Unexpected KG schema: {list(kg.columns)}")
    link = pd.read_csv(source_files["link"], sep="\t", dtype=str)
    if list(link.columns) != LINK_FIELDS:
        raise ValueError(f"Unexpected .link schema: {list(link.columns)}")

    model_items = catalog & set(link["item_id:token"])
    if model_items != catalog:
        raise ValueError(f"{len(catalog - model_items)} seen-train items have no .link entry")
    link = link[link["item_id:token"].isin(catalog)].copy()
    performed = kg[(kg["relation_id:token"] == "performed_by")
                   & kg["head_id:token"].isin(catalog)].copy()
    if performed.empty or set(performed["head_id:token"]) != catalog:
        missing_artist = catalog - set(performed["head_id:token"])
        raise ValueError(f"Fold catalog has {len(missing_artist)} items without performed_by KG edges")
    artists = set(performed["tail_id:token"])
    artist_relations = kg[
        (kg["head_id:token"].isin(artists))
        & (kg["relation_id:token"].isin({
            "artist_tag_specific", "artist_tag_common", "artist_tag_broad"
        }))
    ].copy()
    similar = kg[
        (kg["relation_id:token"] == "similar_to")
        & kg["head_id:token"].isin(artists)
        & kg["tail_id:token"].isin(artists)
    ].copy()
    model_kg = pd.concat([performed, artist_relations, similar], ignore_index=True)
    model_kg = model_kg.drop_duplicates(KG_FIELDS).sort_values(KG_FIELDS, kind="stable")

    output_root.mkdir(parents=True)
    model_dir = output_root / "lastfm1k"
    evaluation_dir = output_root / "evaluation"
    model_dir.mkdir()
    evaluation_dir.mkdir()
    for split, frame in model_splits.items():
        write_tsv(frame[INTER_FIELDS], model_dir / f"lastfm1k.{split}.inter")
    write_tsv(model_kg[KG_FIELDS], model_dir / "lastfm1k.kg")
    write_tsv(link[LINK_FIELDS], model_dir / "lastfm1k.link")

    pd.DataFrame({"user_id": heldout}).to_csv(
        evaluation_dir / "holdout_users.tsv", sep="\t", index=False, lineterminator="\n"
    )
    for split, frame in holdout_splits.items():
        frame[INTER_FIELDS].sort_values(["user_id:token", "timestamp:float", "item_id:token"], kind="stable") \
            .to_csv(evaluation_dir / f"holdout_{split}.tsv", sep="\t", index=False, lineterminator="\n")

    coverage = {}
    for split in ("valid", "test"):
        targets = holdout_splits[split]
        kept = targets[targets["item_id:token"].isin(catalog)]
        coverage[split] = {
            "pairs_before_catalog_filter": int(len(targets)),
            "pairs_in_fold_catalog": int(len(kept)),
            "warm_catalog_coverage": float(len(kept) / len(targets)) if len(targets) else None,
            "users_with_retained_targets": int(kept["user_id:token"].nunique()),
        }

    manifest = {
        "protocol": "stratified user-disjoint fold from processed eval cohort; fold catalog from seen-user train",
        "source_data_dir": str(source),
        "output_root": str(output_root),
        "split_seed": seed,
        "holdout_fraction": fraction,
        "strata": strata,
        "eligible_users_after_original_kcore": int(len(train_users)),
        "seen_users": int(len(seen)),
        "heldout_users": int(len(heldout)),
        "heldout_user_sha256": sha256_lines(heldout),
        "catalog_items": int(len(catalog)),
        "fold_kg_triples": int(len(model_kg)),
        "fold_links": int(len(link)),
        "model_interaction_rows": {k: int(len(v)) for k, v in model_splits.items()},
        "evaluation_holdout_rows": {k: int(len(v)) for k, v in holdout_splits.items()},
        "holdout_target_coverage": coverage,
        "item_history_exclusion": "evaluator masks all holdout interactions before each target period; fold-in uses only K support tracks",
        "fold_in_profile": "first K eligible catalog tracks from holdout train, sorted by timestamp then item token",
        "artifacts": {
            "model_data_dir": str(model_dir),
            "holdout_eval_dir": str(evaluation_dir),
        },
    }
    (output_root / "fold_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_SOURCE,
                        help="processed eval dataset folder (default: data/processed/lastfm1k)")
    parser.add_argument("--output-root", type=Path,
                        help="new fold output folder; default data/processed/cold_user/fold_<seed>")
    parser.add_argument("--holdout-frac", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--strata", type=int, default=5,
                        help="number of activity-rank strata based on train interaction counts")
    args = parser.parse_args()
    if not 0 < args.holdout_frac < 1:
        parser.error("--holdout-frac must be strictly between 0 and 1")
    if args.strata < 1:
        parser.error("--strata must be positive")
    output = args.output_root or DEFAULT_OUTPUT_ROOT / f"fold_{args.split_seed}"
    result = prepare(args.data_dir, output, args.holdout_frac, args.split_seed, args.strata)
    manifest = json.loads((result / "fold_manifest.json").read_text(encoding="utf-8"))
    print(f"Prepared fold at {result}")
    print(f"seen={manifest['seen_users']}, holdout={manifest['heldout_users']}, "
          f"catalog={manifest['catalog_items']:,}, KG triples={manifest['fold_kg_triples']:,}")
    print(json.dumps(manifest["holdout_target_coverage"], indent=2))


if __name__ == "__main__":
    main()
