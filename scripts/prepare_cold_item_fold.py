"""Prepare a LightKG "item-fold": train with the existing cold tracks absent from the KG.

Why this exists
----------------
The standing cold-item evaluation (D12/D26, `cold_tracks.tsv` /
`cold_eval_pairs.tsv`) measures tracks that have a `performed_by` KG edge
*during training*, even though they have zero interactions. The decision
gate run on 2026-12-08 (`experiments/cold_item_embedding_drift.py`,
`docs/results/EXPERIMENT_LOG.md` section 11) showed those tracks' raw
embeddings drift ~45% as much as warm items' during training -- they are
NOT a stand-in for a track added *after* the model is already deployed
(which would never receive any gradient at all). This fold removes that
confound: it is byte-identical to `data/processed/lastfm1k` except every
`performed_by` triple whose head is one of the 36,222 cold tracks is
stripped out of `lastfm1k.kg`, so those tracks are not KG entities during
training at all. `.train/.valid/.test.inter` and `.link` are untouched
(symlinked, not copied) because cold tracks were never interacted with and
were never in `.link` in the first place (DECISION_LOG.md B2).

After training a checkpoint on this fold, `eval_cold_item_foldin.py` restores
each cold track's real `performed_by` edge against a model built on the
*original* dataset, patches in the fold checkpoint's trained weights by
token, and runs one inference pass -- "add the edge, infer once, no
retrain" -- which is the scenario this fold exists to measure.

Example (from the repository root):
    uv run python scripts/prepare_cold_item_fold.py

Checked in prepare():
    - every cold track is a `performed_by` head in the source KG (sanity:
      matches cold_tracks.tsv exactly);
    - after filtering, none of the 36,222 cold tokens remain as a head of
      any triple in the fold's KG (the actual leakage guard);
    - no non-cold triple is dropped (removed count == len(cold_tracks)).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "processed" / "lastfm1k"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "cold_item" / "fold_main"
KG_FIELDS = ["head_id:token", "relation_id:token", "tail_id:token"]
UNCHANGED_FILES = ("lastfm1k.train.inter", "lastfm1k.valid.inter", "lastfm1k.test.inter", "lastfm1k.link")


def sha256_lines(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def write_tsv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, sep="\t", index=False, lineterminator="\n")


def prepare(source: Path, output_root: Path) -> Path:
    source = source.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    kg_path = source / "lastfm1k.kg"
    cold_tracks_path = source / "cold_tracks.tsv"
    missing = [str(p) for p in (kg_path, cold_tracks_path, *(source / f for f in UNCHANGED_FILES)) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing processed eval files:\n  " + "\n  ".join(missing))
    if output_root.exists():
        raise FileExistsError(f"Output already exists; choose a new path: {output_root}")

    kg = pd.read_csv(kg_path, sep="\t", dtype=str)
    if list(kg.columns) != KG_FIELDS:
        raise ValueError(f"Unexpected KG schema: {list(kg.columns)}")
    cold_tracks = pd.read_csv(cold_tracks_path, sep="\t", dtype=str)["entity_id"].tolist()
    cold_set = set(cold_tracks)
    if len(cold_set) != len(cold_tracks):
        raise ValueError("Duplicate entity_id values in cold_tracks.tsv")

    cold_heads = kg[kg["head_id:token"].isin(cold_set)]
    if set(cold_heads["head_id:token"]) != cold_set:
        missing_heads = cold_set - set(cold_heads["head_id:token"])
        raise ValueError(f"{len(missing_heads)} cold tracks are not a KG head at all "
                          f"(e.g. {sorted(missing_heads)[:3]}); expected every one to have a performed_by edge")
    non_performed = cold_heads[cold_heads["relation_id:token"] != "performed_by"]
    if not non_performed.empty:
        raise ValueError(f"{len(non_performed)} cold-track triples use a relation other than performed_by "
                          f"(e.g. {non_performed.iloc[0].to_dict()}); fold logic assumes cold tracks are only "
                          "ever a performed_by head")

    fold_kg = kg[~kg["head_id:token"].isin(cold_set)].copy()
    removed = kg[kg["head_id:token"].isin(cold_set)]
    if len(fold_kg) + len(removed) != len(kg):
        raise ValueError("Row accounting mismatch while filtering the KG")
    if len(removed) != len(cold_set):
        raise ValueError(f"Expected to remove exactly {len(cold_set)} triples (one per cold track), "
                          f"removed {len(removed)}")
    leaked = set(fold_kg["head_id:token"]) & cold_set
    if leaked:
        raise ValueError(f"{len(leaked)} cold tokens still head a triple after filtering (e.g. {sorted(leaked)[:3]})")

    relation_breakdown = removed["relation_id:token"].value_counts().to_dict()

    output_root.mkdir(parents=True)
    model_dir = output_root / "lastfm1k"
    model_dir.mkdir()
    write_tsv(fold_kg, model_dir / "lastfm1k.kg")
    for name in UNCHANGED_FILES:
        target = model_dir / name
        rel_source = os.path.relpath(source / name, model_dir)
        target.symlink_to(rel_source)

    # Sanity: a handful of artists that lose cold-track edges here, for the record
    # (expected and harmless -- the fold's graph is not byte-identical to the main
    # one for those artists' degree, only the 36,222 cold-track nodes are removed).
    affected_artists = removed["tail_id:token"].value_counts()
    sample_artists = affected_artists.head(5).index.tolist()
    artist_degree_note = {
        artist: {
            "cold_children_removed": int(affected_artists[artist]),
            "main_kg_in_degree_as_tail": int((kg["tail_id:token"] == artist).sum()),
            "fold_kg_in_degree_as_tail": int((fold_kg["tail_id:token"] == artist).sum()),
        }
        for artist in sample_artists
    }

    manifest = {
        "protocol": "item-fold: fold's KG = source KG minus every performed_by triple headed by a cold track; "
                     ".inter/.link files are symlinked unchanged (cold tracks were never interacted with or "
                     "in .link). Used to train a checkpoint whose entity vocab excludes the 36,222 cold tracks, "
                     "so eval_cold_item_foldin.py can measure a true post-deploy new-item scenario by restoring "
                     "the edge and running one inference pass without retraining.",
        "source_data_dir": str(source),
        "output_root": str(output_root),
        "cold_tracks_file": str(cold_tracks_path),
        "cold_tracks_removed": len(cold_set),
        "cold_tracks_sha256": sha256_lines(sorted(cold_set)),
        "source_kg_triples": int(len(kg)),
        "fold_kg_triples": int(len(fold_kg)),
        "removed_triples_relation_breakdown": {k: int(v) for k, v in relation_breakdown.items()},
        "unchanged_files_symlinked": list(UNCHANGED_FILES),
        "side_effect_note": "artists that performed a cold track lose that track's in-degree edge in this fold's "
                             "KG; this fold is therefore not otherwise byte-identical in artist degree to the main "
                             "lastfm1k KG. Sample below, full breakdown not stored.",
        "sample_affected_artist_degree": artist_degree_note,
    }
    (output_root / "fold_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_SOURCE,
                        help="processed eval dataset folder (default: data/processed/lastfm1k)")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help="new fold output folder (default: data/processed/cold_item/fold_main)")
    args = parser.parse_args()
    result = prepare(args.data_dir, args.output_root)
    manifest = json.loads((result / "fold_manifest.json").read_text(encoding="utf-8"))
    print(f"Prepared fold at {result}")
    print(f"removed {manifest['cold_tracks_removed']:,} performed_by triples "
          f"({manifest['source_kg_triples']:,} -> {manifest['fold_kg_triples']:,} KG triples)")
    print(json.dumps(manifest["removed_triples_relation_breakdown"], indent=2))


if __name__ == "__main__":
    main()
