"""Post-deploy cold-item evaluation: "add the KG edge after training, infer once, no retrain."

Why this exists
---------------
The standing cold table (`eval_cold.py`, `EXPERIMENT_RESULTS.md` section 3)
scores tracks that already had a `performed_by` KG edge *during* training
(D12/D26), even though they had zero interactions. The decision gate run on
2026-12-08 (`experiments/cold_item_embedding_drift.py`,
`docs/results/EXPERIMENT_LOG.md` section 11) showed those tracks' raw
embeddings drift ~45% as much as warm items' during training -- they are not
a stand-in for a track added *after* the model is already deployed, which
never receives any gradient at all. `scripts/prepare_cold_item_fold.py`
builds a fold with the KG edge removed so a checkpoint can be trained
without ever seeing it; this module measures what restoring it after the
fact, with one inference pass and no retraining, actually buys.

Two modes
---------
``--checkpoint PATH`` (a LightKG checkpoint trained on the item-fold, e.g.
``runs/lightkg/gpu/colditem_s2020/checkpoints/*.pth``): rebuilds a *fresh*
model on the original (unfiltered) ``lastfm1k`` -- which has every cold
track's real ``performed_by`` edge -- and patches in the fold checkpoint's
trained raw lookup-table rows (user/entity/relation embeddings, matched by
token string because the two datasets' vocabularies are different sizes, so
their internal integer ids do not line up). Cold-track rows have no match in
the fold's (smaller) vocabulary and are left at their fresh random init --
exactly "a track that did not exist when this model was trained". One
``model.forward()`` call then propagates over the full graph once, with no
gradient. Scored against the same cold table as ``eval_cold.py`` so the
numbers are directly comparable row-for-row (same items, same positives;
only variable changed is "KG edge present during training vs. added after").

``--lightgcn-checkpoint PATH`` (a plain LightGCN checkpoint on the ordinary,
non-fold ``lastfm1k``): LightGCN has no KG channel, so a cold track never
gets a trained row regardless of any fold -- no fold training is needed for
this control. It appends one freshly initialised (xavier uniform) row per
cold track to the model's own propagated item embeddings and scores the same
table. Expected to land close to the existing ``random`` baseline; the point
of including it is to show LightGCN has no mechanism to do better than
random for a track added after deploy, unlike LightKG's indirect
artist-mediated signal.

Usage (repo root, envs/lightkg active; CPU is enough for a smoke test, GPU
recommended for the real run -- LightKG's forward pass over the full
106k-entity graph is the same cost as a normal epoch's evaluation):
    export PYTHONPATH="$PWD/src"
    python -m rec_sys_kg.lightkg.eval_cold_item_foldin \\
        --checkpoint runs/lightkg/gpu/colditem_s2020/checkpoints/*.pth \\
        --device cuda:0
    python -m rec_sys_kg.lightkg.eval_cold_item_foldin \\
        --lightgcn-checkpoint runs/lightgcn/lightgcn_s2020/checkpoints/*.pth --device cuda:0
Output: printed table plus JSON (default: ``cold_foldin_result.json`` next to
the checkpoint's run folder).
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .eval_cold import (DEFAULT_DATA_DIR, baseline_embeddings, cold_targets, load_files,
                         print_table, rank_metrics, recbole_numbers)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FOLD_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "cold_item" / "fold_main" / "lastfm1k"


def resolve_checkpoint(pattern: Path) -> Path:
    matches = sorted(glob.glob(str(pattern)))
    path = Path(matches[0]) if matches else pattern
    if not path.is_file():
        raise SystemExit(f"Checkpoint not found: {pattern}")
    return path.expanduser().resolve()


# ----------------------------------------------------------------------- LightKG item-fold
def load_fold_raw_tables(checkpoint_file: Path, fold_data_dir: Path, device: str):
    """Rebuild a LightKG item-fold checkpoint's own dataset and return its RAW
    (pre-propagation) lookup tables -- the values to patch into the full-graph
    model, not the fold's own propagated output.

    Returns:
        (fold_dataset, tables, config, model_class). ``tables`` has numpy
        arrays ``user``, ``entity``, ``relation`` (row 0 of each is RecBole's
        [PAD] row).
    """
    import torch
    from recbole.data import create_dataset, data_preparation

    from .full_matrix import LightKGFullMatrix
    from .on_demand import LightKGOnDemand
    from .on_demand_gpu import LightKGGpu

    classes = {"LightKGGpu": LightKGGpu, "LightKGOnDemand": LightKGOnDemand, "LightKGFullMatrix": LightKGFullMatrix}
    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    config = checkpoint["config"]
    if config["model"] not in classes:
        raise SystemExit(f"{config['model']} is not a LightKG checkpoint")
    config.final_config_dict["data_path"] = str(fold_data_dir)
    config.final_config_dict["device"] = torch.device(device)
    config.final_config_dict["cos_loss"] = 0
    runner_argv = sys.argv
    sys.argv = [runner_argv[0]]
    try:
        fold_dataset = create_dataset(config)
        train_data, _, _ = data_preparation(config, fold_dataset)
    finally:
        sys.argv = runner_argv
    model_class = classes[config["model"]]
    model = model_class(config=config, dataset=train_data._dataset).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    model.eval()
    tables = {
        "user": model.user_embedding.weight.detach().clone().cpu().numpy(),
        "entity": model.entity_embedding.weight.detach().clone().cpu().numpy(),
        "relation": model.relation_embedding.weight.detach().clone().cpu().numpy(),
    }
    return fold_dataset, tables, config, model_class


def patch_by_token(src_dataset, src_table: np.ndarray, src_field: str,
                    dst_dataset, dst_weight: np.ndarray, dst_field: str, *, require_full_coverage: bool) -> int:
    """Copy ``src_table`` rows into ``dst_weight`` at matching token positions, in place.

    Row 0 of ``src_table`` ([PAD]) is skipped. A source token absent from
    ``dst_dataset`` raises -- the two vocabularies disagreeing is always a
    bug for this patch. When ``require_full_coverage`` every destination
    token must also exist in the source (used for user/relation, whose vocab
    is expected to be identical between the fold and the full dataset --
    neither users nor relation *types* are affected by removing the cold
    tracks' KG triples). When False, the destination may have tokens the
    source lacks (used for entities: the full dataset has the cold tracks the
    fold never saw, and those rows are intentionally left untouched, i.e.
    still fresh random init -- that is the entire point of this fold).

    Returns the number of rows patched.
    """
    src_tokens = [str(t) for t in src_dataset.field2id_token[src_field][1:]]
    dst_ids = np.asarray(dst_dataset.token2id(dst_field, src_tokens), dtype=np.int64)
    dst_weight[dst_ids] = src_table[1:]
    if require_full_coverage:
        dst_tokens = {str(t) for t in dst_dataset.field2id_token[dst_field][1:]}
        src_token_set = set(src_tokens)
        if dst_tokens != src_token_set:
            only_dst = dst_tokens - src_token_set
            only_src = src_token_set - dst_tokens
            raise ValueError(
                f"{dst_field}: expected identical vocab between fold and full dataset, "
                f"{len(only_dst)} only in full (e.g. {sorted(only_dst)[:3]}), "
                f"{len(only_src)} only in fold (e.g. {sorted(only_src)[:3]})"
            )
    return len(src_tokens)


def patch_relation_table(src_dataset, src_table: np.ndarray, src_field: str,
                          dst_dataset, dst_weight: np.ndarray, dst_field: str) -> int:
    """Copy LightKG's relation embedding table wholesale (not via token2id, unlike
    patch_by_token above).

    LightKG sizes ``relation_embedding`` as ``2 * n_relations - 1`` rows: row 0 is
    [PAD], rows ``1..n_relations-1`` are the forward relations aligned to
    ``field2id_token``, and the remaining ``n_relations-1`` rows are the *reverse*
    relations the model adds internally -- positional constructs with no vocabulary
    token, so ``token2id`` cannot address them. Removing the cold tracks'
    ``performed_by`` triples changes no relation *type* (only which tracks carry
    that relation), so the fold's and full dataset's relation vocabularies are
    expected to be identical, in which case the whole table lines up position by
    position and can be copied directly.
    """
    src_tokens = [str(t) for t in src_dataset.field2id_token[src_field]]
    dst_tokens = [str(t) for t in dst_dataset.field2id_token[dst_field]]
    if src_tokens != dst_tokens:
        raise ValueError(
            f"{dst_field}: expected the exact same relation vocab (same tokens, same order) "
            f"between fold and full dataset; fold={src_tokens}, full={dst_tokens}"
        )
    if src_table.shape != dst_weight.shape:
        raise ValueError(
            f"{dst_field}: relation embedding table shape differs despite identical vocab "
            f"({src_table.shape} vs {dst_weight.shape}) -- 2*n_relations-1 sizing assumption may be stale"
        )
    dst_weight[:] = src_table
    return src_table.shape[0]


def warm_check(dataset, user_emb: np.ndarray, item_emb: np.ndarray, files: dict, splits: list) -> dict:
    """Same ranking code as eval_cold.py's warm check, factored out for reuse here."""
    uid_field, iid_field = dataset.uid_field, dataset.iid_field
    if hasattr(dataset, "entity_field"):
        sample = files["train"]["item"].iloc[:50].tolist()
        if not np.array_equal(dataset.token2id(iid_field, sample), dataset.token2id(dataset.entity_field, sample)):
            raise SystemExit("Item ids and entity ids of linked items differ; the warm check would be wrong")

    def user_vector(user):
        return user_emb[dataset.token2id(uid_field, user)]

    out = {}
    for split, history_splits in (("valid", ["train"]), ("test", ["train", "valid"])):
        if split not in splits:
            continue
        target = files[split]
        history = pd.concat([files[s] for s in history_splits])
        positives = {u: dataset.token2id(iid_field, g.tolist()) for u, g in target.groupby("user")["item"]}
        excluded = {u: np.append(dataset.token2id(iid_field, g.tolist()), 0)
                    for u, g in history.groupby("user")["item"]}
        users = sorted(positives)
        out[split] = rank_metrics(lambda u: item_emb @ user_vector(u), users, positives, excluded, dataset.item_num)
    return out


def foldin_cold_results(checkpoint_file: Path, fold_data_dir: Path, full_data_dir: Path, device: str,
                         splits: list, files: dict, seed: int) -> dict:
    """Patch a LightKG item-fold checkpoint's trained weights into the full graph and
    run one inference pass; score the cold table and run the warm check."""
    import torch
    from recbole.data import create_dataset, data_preparation

    fold_dataset, tables, config, model_class = load_fold_raw_tables(checkpoint_file, fold_data_dir, device)

    config.final_config_dict["data_path"] = str(full_data_dir)
    runner_argv = sys.argv
    sys.argv = [runner_argv[0]]
    try:
        full_dataset = create_dataset(config)
        full_train_data, _, _ = data_preparation(config, full_dataset)
    finally:
        sys.argv = runner_argv
    # Cold-track rows are left at this model's fresh init (see patch_by_token below), so
    # that init must be explicitly seeded -- create_dataset/data_preparation above do not
    # touch torch's RNG themselves, and otherwise this draw would depend on unrelated prior
    # RNG consumption and not be reproducible across reruns of this script.
    torch.manual_seed(seed)
    full_model = model_class(config=config, dataset=full_train_data._dataset).to(device)

    uid_field = full_dataset.uid_field
    entity_field = full_dataset.entity_field
    relation_field = full_dataset.relation_field

    user_weight = full_model.user_embedding.weight.detach().clone().cpu().numpy()
    entity_weight = full_model.entity_embedding.weight.detach().clone().cpu().numpy()
    relation_weight = full_model.relation_embedding.weight.detach().clone().cpu().numpy()

    n_user = patch_by_token(fold_dataset, tables["user"], uid_field, full_dataset, user_weight, uid_field,
                             require_full_coverage=True)
    n_relation = patch_relation_table(fold_dataset, tables["relation"], relation_field, full_dataset,
                                       relation_weight, relation_field)
    n_entity = patch_by_token(fold_dataset, tables["entity"], entity_field, full_dataset, entity_weight,
                               entity_field, require_full_coverage=False)

    cold_tracks = files["cold_tracks"]
    full_entity_tokens = {str(t) for t in full_dataset.field2id_token[entity_field][1:]}
    fold_entity_tokens = {str(t) for t in fold_dataset.field2id_token[entity_field][1:]}
    untouched = full_entity_tokens - fold_entity_tokens
    if untouched != set(cold_tracks):
        raise ValueError(
            f"Entities only in the full dataset should be exactly the {len(cold_tracks)} cold tracks "
            f"(the ones left at fresh random init); got {len(untouched)} (e.g. {sorted(untouched)[:3]}). "
            "Either the fold was built differently than prepare_cold_item_fold.py expects, or cold_tracks.tsv "
            "has changed since the fold was prepared."
        )

    with torch.no_grad():
        full_model.user_embedding.weight.data.copy_(torch.as_tensor(user_weight, device=device))
        full_model.entity_embedding.weight.data.copy_(torch.as_tensor(entity_weight, device=device))
        full_model.relation_embedding.weight.data.copy_(torch.as_tensor(relation_weight, device=device))
    full_model.eval()
    full_model.test = True  # no message dropout (eval() already disables it)
    with torch.no_grad():
        user_emb, entity_emb = full_model.forward()
    user_emb = user_emb.cpu().numpy()
    entity_emb = entity_emb.cpu().numpy()

    cold_ids = full_dataset.token2id(entity_field, cold_tracks)
    if np.any(cold_ids < full_dataset.item_num):
        raise SystemExit("Some cold tracks got item ids; expected them to be KG-only entities")
    cold_emb = entity_emb[cold_ids]
    cold_index = pd.Series(np.arange(len(cold_tracks)), index=cold_tracks)

    def user_vector(user):
        return user_emb[full_dataset.token2id(uid_field, user)]

    out = {"cold": {}, "patched_rows": {"user": n_user, "relation": n_relation, "entity": n_entity},
           "untouched_entity_rows": len(untouched), "model": config["model"]}
    for split in splits:
        users, positives, excluded = cold_targets(files, cold_index, split)
        out["cold"][split] = rank_metrics(lambda u: cold_emb @ user_vector(u), users, positives, excluded,
                                          len(cold_tracks))
    item_emb = entity_emb[: full_dataset.item_num]
    out["warm_check"] = warm_check(full_dataset, user_emb, item_emb, files, splits)
    return out


# ----------------------------------------------------------------------- LightGCN control
def lightgcn_cold_results(checkpoint_file: Path, full_data_dir: Path, device: str, splits: list, files: dict,
                           seed: int) -> dict:
    """LightGCN has no KG channel: append one fresh-random row per cold track to its own
    propagated item embeddings (no fold needed) and score the same cold table."""
    import torch
    from recbole.model.init import xavier_uniform_initialization

    dataset, user_emb, item_emb, config = baseline_embeddings(checkpoint_file, full_data_dir, device)
    cold_tracks = files["cold_tracks"]
    torch.manual_seed(seed)
    cold_table = torch.nn.Embedding(len(cold_tracks), item_emb.shape[1])
    xavier_uniform_initialization(cold_table)
    cold_emb = cold_table.weight.detach().cpu().numpy()
    cold_index = pd.Series(np.arange(len(cold_tracks)), index=cold_tracks)
    uid_field = dataset.uid_field

    def user_vector(user):
        return user_emb[dataset.token2id(uid_field, user)]

    out = {"cold": {}, "model": config["model"]}
    for split in splits:
        users, positives, excluded = cold_targets(files, cold_index, split)
        out["cold"][split] = rank_metrics(lambda u: cold_emb @ user_vector(u), users, positives, excluded,
                                          len(cold_tracks))
    out["warm_check"] = warm_check(dataset, user_emb, item_emb, files, splits)
    return out


# ----------------------------------------------------------------------- report
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        help="LightKG item-fold checkpoint (patch-and-reinfer mode)")
    parser.add_argument("--fold-data-dir", type=Path, default=DEFAULT_FOLD_DATA_DIR,
                        help="fold directory used to train --checkpoint (default: data/processed/cold_item/"
                             "fold_main/lastfm1k)")
    parser.add_argument("--lightgcn-checkpoint", type=Path,
                        help="plain LightGCN checkpoint on the ordinary lastfm1k (random-pad control mode)")
    parser.add_argument("--full-data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="the original, unfiltered dataset (default: data/processed/lastfm1k)")
    parser.add_argument("--splits", nargs="+", choices=("valid", "test"), default=["valid", "test"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2026,
                        help="seed for the cold-track rows' fresh random init (both modes)")
    parser.add_argument("--out", type=Path, help="output JSON (default: next to the checkpoint run folder)")
    args = parser.parse_args()
    if bool(args.checkpoint) == bool(args.lightgcn_checkpoint):
        parser.error("pass exactly one of --checkpoint or --lightgcn-checkpoint")

    full_data_dir = args.full_data_dir.expanduser().resolve()
    files = load_files(full_data_dir)
    print(f"Cold candidates: {len(files['cold_tracks']):,} tracks; cold pairs: "
          f"{(files['cold']['part'] == 'valid').sum():,} valid, {(files['cold']['part'] == 'test').sum():,} test",
          flush=True)

    if args.checkpoint:
        checkpoint_file = resolve_checkpoint(args.checkpoint)
        fold_data_dir = args.fold_data_dir.expanduser().resolve()
        result = foldin_cold_results(checkpoint_file, fold_data_dir, full_data_dir, args.device, args.splits, files,
                                      args.seed)
        method_key = "lightkg_foldin_patch"
    else:
        checkpoint_file = resolve_checkpoint(args.lightgcn_checkpoint)
        result = lightgcn_cold_results(checkpoint_file, full_data_dir, args.device, args.splits, files, args.seed)
        method_key = "lightgcn_random_pad"

    report = {
        "checkpoint": str(checkpoint_file),
        "model": result["model"],
        "method": method_key,
        "data_dir": str(full_data_dir),
        "command": sys.argv,
        "cold": {split: {method_key: result["cold"][split]} for split in args.splits},
    }
    if "patched_rows" in result:
        report["patched_rows"] = result["patched_rows"]
        report["fold_data_dir"] = str(args.fold_data_dir.expanduser().resolve())
    report["warm_check"] = {"ours": result["warm_check"], "recbole": recbole_numbers(checkpoint_file)}

    for split in args.splits:
        print_table(f"COLD tracks, {split} (post-deploy fold-in: {method_key})", report["cold"][split])
    print("\nWarm check (same ranking code vs RecBole; moderate drift from the restored cold edges is expected "
          "for lightkg_foldin_patch -- artists' in-degree changes -- and should match closely for "
          "lightgcn_random_pad, which changes nothing about the trained graph):")
    for split, ours in report["warm_check"]["ours"].items():
        theirs = (report["warm_check"]["recbole"].get(split) or {}).get("ndcg@10")
        shown = f"{theirs:.4f}" if theirs is not None else "n/a (no result.json/test_result.json)"
        print(f"  {split}: ours NDCG@10 {ours['ndcg@10']:.4f} ({ours['users']} users), RecBole {shown}")

    out = args.out or checkpoint_file.parent.parent / "cold_foldin_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
