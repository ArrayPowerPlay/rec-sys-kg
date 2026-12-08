"""Separate cold-item evaluation for LightKG (the "cold table", option B of 2026-11-25).

What is measured
----------------
A *cold* track is a track outside the train catalogue whose artist is known
(D6/D12). RecBole's valid/test files contain only warm items, so the cold pairs
were exported separately to ``cold_eval_pairs.tsv`` (user, track, part). This
script ranks, for every user, **only the cold tracks** and checks the ones the
user really listened to for the first time in the split:

* candidates: every track of ``cold_tracks.tsv`` (all of them are KG entities
  with one ``performed_by`` edge; 36,222 on the current data);
* evaluated users: users with >= 1 cold positive in the split (valid or test);
* excluded from a user's ranking: cold tracks the user already has in an
  earlier split (test excludes the user's valid cold pairs; valid excludes
  nothing, because cold tracks are not in train by definition);
* metrics: Recall@K, NDCG@K, MRR@K exactly like RecBole's full ranking.

Methods in the table
--------------------
* ``lightkg``: score = user embedding . entity embedding of the cold track,
  both after LightKG's propagation (the cold track gets its signal through the
  KG, mainly its artist). Read from a checkpoint; nothing is trained.
* ``random``: random order (mean of ``--tie-seeds`` orders).
* ``artist_popularity``: number of train interactions on the track's artist
  (same for every user).
* ``user_artist_affinity``: number of the user's own train interactions with
  the track's artist, ties broken by artist popularity. A strong, obvious
  heuristic that the web could use without any model.
  Ties that remain (tracks of the same artist) are broken at random; the
  baselines report the mean over ``--tie-seeds`` random tie-breaks.
LightGCN cannot score cold tracks (they have no trained embedding), so it is
not in this table; its warm numbers come from the normal RecBole evaluation.

Known limitation (write it in the report): the cold candidate set comes from
D12, i.e. tracks that >= 2 users listened to *after* t1, so it is chosen with
evaluation-period information. This makes absolute numbers optimistic but
affects every method in the table equally, so the comparison stays fair.

Warm check
----------
With a checkpoint, the script also recomputes the usual (warm) metrics with the
same ranking code and prints them next to RecBole's numbers from
``result.json`` / ``test_result.json`` when present. Matching numbers show the
evaluator and the item/entity mapping are right.

Usage (repo root; the baselines need only numpy/pandas, a checkpoint needs the
envs/lightkg environment; CPU is enough, ~1-2 minutes):
    export PYTHONPATH="$PWD/src"
    python -m rec_sys_kg.lightkg.eval_cold                     # baselines only
    python -m rec_sys_kg.lightkg.eval_cold --checkpoint runs/lightkg/gpu/base_s2020/checkpoints/*.pth
Output: printed table plus JSON (default: ``cold_result.json`` next to the
checkpoint folder, or ``runs/cold_baselines/cold_result.json`` without one).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "lastfm1k"
TOPK = (10, 20)
METRIC_KEYS = [f"{m}@{k}" for m in ("recall", "ndcg", "mrr") for k in TOPK]


# ----------------------------------------------------------------------------- data
def read_inter(path: Path) -> pd.DataFrame:
    """Read a RecBole atomic .inter file and return columns user, item (strings)."""
    frame = pd.read_csv(path, sep="\t", usecols=[0, 1], dtype=str)
    frame.columns = ["user", "item"]
    return frame


def load_files(data_dir: Path) -> dict:
    """Load the interaction splits, cold pairs, cold tracks and track->artist edges.

    Returns:
        dict with DataFrames ``train``, ``valid``, ``test`` (user, item), ``cold``
        (user, item, part), list ``cold_tracks`` and Series ``artist_of``
        (track token -> artist token, from the ``performed_by`` triples).
    """
    files = {split: read_inter(data_dir / f"lastfm1k.{split}.inter") for split in ("train", "valid", "test")}
    cold = pd.read_csv(data_dir / "cold_eval_pairs.tsv", sep="\t", dtype=str)[["user_id", "item_id", "part"]]
    cold.columns = ["user", "item", "part"]
    cold_tracks = pd.read_csv(data_dir / "cold_tracks.tsv", sep="\t", dtype=str)["entity_id"].tolist()
    kg = pd.read_csv(data_dir / "lastfm1k.kg", sep="\t", dtype=str)
    kg.columns = ["head", "relation", "tail"]
    performed = kg[kg["relation"] == "performed_by"].drop_duplicates("head")
    files.update(cold=cold, cold_tracks=cold_tracks, artist_of=performed.set_index("head")["tail"])
    unknown = set(cold["item"]) - set(cold_tracks)
    if unknown:
        raise SystemExit(f"{len(unknown)} cold positives are not in cold_tracks.tsv (e.g. {sorted(unknown)[:3]})")
    missing_artist = [t for t in cold_tracks if t not in files["artist_of"].index]
    if missing_artist:
        raise SystemExit(f"{len(missing_artist)} cold tracks have no performed_by edge (e.g. {missing_artist[:3]})")
    return files


# ----------------------------------------------------------------------------- metrics
def rank_metrics(score_fn, users: list, positives: dict, excluded: dict, num_candidates: int) -> dict:
    """Full-ranking Recall/NDCG/MRR@K averaged over `users`, RecBole style.

    Args:
        score_fn: function(user) -> float array of length `num_candidates`.
        users: users to evaluate (each must have >= 1 positive).
        positives: user -> int array of positive candidate positions.
        excluded: user -> int array of candidate positions removed from ranking.
        num_candidates: size of the candidate list.

    Returns:
        dict ``users`` plus one float per metric key.
    """
    max_k = max(TOPK)
    discounts = 1.0 / np.log2(np.arange(2, max_k + 2))
    sums = dict.fromkeys(METRIC_KEYS, 0.0)
    for user in users:
        scores = np.asarray(score_fn(user), dtype=np.float64).copy()
        assert scores.shape == (num_candidates,)
        drop = excluded.get(user)
        if drop is not None and len(drop):
            scores[drop] = -np.inf
        top = np.argpartition(-scores, max_k)[:max_k]
        top = top[np.argsort(-scores[top], kind="stable")]
        pos = positives[user]
        hits = np.isin(top, pos).astype(float)
        for k in TOPK:
            h = hits[:k]
            sums[f"recall@{k}"] += h.sum() / len(pos)
            sums[f"ndcg@{k}"] += (h * discounts[:k]).sum() / discounts[: min(k, len(pos))].sum()
            first = np.flatnonzero(h)
            sums[f"mrr@{k}"] += 1.0 / (first[0] + 1) if len(first) else 0.0
    return {"users": len(users), **{key: value / len(users) for key, value in sums.items()}}


def mean_over_seeds(results: list) -> dict:
    """Average metric dicts from several tie-break seeds; keep the spread as *_std."""
    out = {"users": results[0]["users"], "tie_seeds": len(results)}
    for key in METRIC_KEYS:
        values = np.array([r[key] for r in results])
        out[key] = float(values.mean())
        out[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return out


def cold_targets(files: dict, cold_index: pd.Series, split: str):
    """Users, positives and exclusions (as candidate positions) of the cold split."""
    cold = files["cold"]
    target = cold[cold["part"] == split]
    positives = {u: cold_index[g].to_numpy() for u, g in target.groupby("user")["item"]}
    excluded = {}
    if split == "test":  # the user's valid cold pairs are history at test time
        excluded = {u: cold_index[g].to_numpy() for u, g in cold[cold["part"] == "valid"].groupby("user")["item"]}
    return sorted(positives), positives, excluded


# ----------------------------------------------------------------------------- baselines
def baseline_results(files: dict, splits: list, tie_seeds: int) -> dict:
    """Evaluate random / artist popularity / user-artist affinity on the cold candidates."""
    cold_tracks = files["cold_tracks"]
    cold_index = pd.Series(np.arange(len(cold_tracks)), index=cold_tracks)
    artist_of = files["artist_of"]
    train = files["train"].assign(artist=files["train"]["item"].map(artist_of))
    if train["artist"].isna().any():
        raise SystemExit("Some train items have no performed_by edge; cannot build artist counts")
    cand_artist = artist_of.reindex(cold_tracks).to_numpy()
    artist_pop = train["artist"].value_counts()
    pop = artist_pop.reindex(cand_artist, fill_value=0).to_numpy(dtype=np.float64)
    user_artist = train.groupby(["user", "artist"]).size()
    affinity = {}
    for user, counts in user_artist.groupby(level=0):
        counts = counts.droplevel(0)
        affinity[user] = counts.reindex(cand_artist, fill_value=0).to_numpy(dtype=np.float64)
    zeros = np.zeros(len(cold_tracks))
    scale = pop.max() + 1.0  # affinity first, popularity breaks its ties

    results = {}
    for split in splits:
        users, positives, excluded = cold_targets(files, cold_index, split)
        per_method = {"random": [], "artist_popularity": [], "user_artist_affinity": []}
        for seed in range(tie_seeds):
            noise = np.random.default_rng(seed).random(len(cold_tracks))  # in [0, 1): only breaks ties
            per_method["random"].append(rank_metrics(lambda u: noise, users, positives, excluded, len(cold_tracks)))
            per_method["artist_popularity"].append(
                rank_metrics(lambda u: pop + noise, users, positives, excluded, len(cold_tracks)))
            per_method["user_artist_affinity"].append(rank_metrics(
                lambda u: affinity.get(u, zeros) * scale + pop + noise, users, positives, excluded, len(cold_tracks)))
        results[split] = {name: mean_over_seeds(values) for name, values in per_method.items()}
    return results


# ----------------------------------------------------------------------------- LightKG
def lightkg_embeddings(checkpoint_file: Path, data_dir: Path, device: str):
    """Rebuild the dataset and model of a LightKG checkpoint and return propagated embeddings.

    The configuration is the one stored in the checkpoint (so no --set is
    needed); only the data path and the device are replaced. The contrastive
    loss is switched off before building the model because it does not change
    the forward pass and its similarity matrix is costly to build.

    Returns:
        (dataset, user_emb, entity_emb, config) with embeddings as numpy arrays.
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
        raise SystemExit(f"{config['model']} is not a LightKG checkpoint; only LightKG can score cold tracks")
    config.final_config_dict["data_path"] = str(data_dir)
    config.final_config_dict["device"] = torch.device(device)
    config.final_config_dict["cos_loss"] = 0
    runner_argv = sys.argv
    sys.argv = [runner_argv[0]]
    try:
        dataset = create_dataset(config)
        train_data, _, _ = data_preparation(config, dataset)
    finally:
        sys.argv = runner_argv
    model = classes[config["model"]](config=config, dataset=train_data._dataset).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    model.eval()
    model.test = True  # no message dropout (eval() already disables it)
    with torch.no_grad():
        user_emb, entity_emb = model.forward()
    return dataset, user_emb.cpu().numpy(), entity_emb.cpu().numpy(), config


def baseline_embeddings(checkpoint_file: Path, data_dir: Path, device: str):
    """Like ``lightkg_embeddings`` but for a plain RecBole baseline (LightGCN) checkpoint.

    LightGCN has no KG entities, so it never scores cold tracks; this only
    returns the propagated user/item embeddings over the model's own catalog
    (needed for fold-in evaluators that only rank warm items, e.g.
    ``eval_cold_user_lightkg.py``).
    """
    import torch
    from recbole.data import create_dataset, data_preparation
    from recbole.model.general_recommender import LightGCN

    classes = {"LightGCN": LightGCN}
    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    config = checkpoint["config"]
    if config["model"] not in classes:
        raise SystemExit(f"{config['model']} is not a supported baseline checkpoint (LightGCN only)")
    config.final_config_dict["data_path"] = str(data_dir)
    config.final_config_dict["device"] = torch.device(device)
    runner_argv = sys.argv
    sys.argv = [runner_argv[0]]
    try:
        dataset = create_dataset(config)
        train_data, _, _ = data_preparation(config, dataset)
    finally:
        sys.argv = runner_argv
    model = classes[config["model"]](config=config, dataset=train_data._dataset).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model.forward()
    return dataset, user_emb.cpu().numpy(), item_emb.cpu().numpy(), config


def model_embeddings(checkpoint_file: Path, data_dir: Path, device: str):
    """Dispatch to ``lightkg_embeddings`` or ``baseline_embeddings`` by checkpoint model.

    Returns ``(dataset, user_emb, item_or_entity_emb, config, is_kg_model)``.
    """
    import torch

    config = torch.load(checkpoint_file, map_location="cpu")["config"]
    if config["model"] == "LightGCN":
        dataset, user_emb, item_emb, config = baseline_embeddings(checkpoint_file, data_dir, device)
        return dataset, user_emb, item_emb, config, False
    dataset, user_emb, entity_emb, config = lightkg_embeddings(checkpoint_file, data_dir, device)
    return dataset, user_emb, entity_emb, config, True


def lightkg_results(files: dict, checkpoint_file: Path, data_dir: Path, device: str, splits: list) -> dict:
    """Cold metrics of a LightKG checkpoint, plus the warm check against RecBole's numbers."""
    dataset, user_emb, entity_emb, config = lightkg_embeddings(checkpoint_file, data_dir, device)
    entity_field, iid_field, uid_field = dataset.entity_field, dataset.iid_field, dataset.uid_field
    cold_tracks = files["cold_tracks"]
    cold_ids = dataset.token2id(entity_field, cold_tracks)
    if np.any(cold_ids < dataset.item_num):
        raise SystemExit("Some cold tracks got item ids; expected them to be KG-only entities")
    cold_emb = entity_emb[cold_ids]
    cold_index = pd.Series(np.arange(len(cold_tracks)), index=cold_tracks)

    def user_vector(user):
        return user_emb[dataset.token2id(uid_field, user)]

    out = {"cold": {}, "warm_check": {}}
    for split in splits:
        users, positives, excluded = cold_targets(files, cold_index, split)
        out["cold"][split] = rank_metrics(lambda u: cold_emb @ user_vector(u), users, positives, excluded,
                                          len(cold_tracks))

    # Warm check: same ranking code on RecBole's own candidates (all items, id 0 is padding).
    sample = files["train"]["item"].iloc[:50].tolist()
    if not np.array_equal(dataset.token2id(iid_field, sample), dataset.token2id(entity_field, sample)):
        raise SystemExit("Item ids and entity ids of linked items differ; the warm check would be wrong")
    item_emb = entity_emb[: dataset.item_num]
    for split, history_splits in (("valid", ["train"]), ("test", ["train", "valid"])):
        if split not in splits:
            continue
        target = files[split]
        history = pd.concat([files[s] for s in history_splits])
        positives = {u: dataset.token2id(iid_field, g.tolist()) for u, g in target.groupby("user")["item"]}
        excluded = {u: np.append(dataset.token2id(iid_field, g.tolist()), 0)
                    for u, g in history.groupby("user")["item"]}
        users = sorted(positives)
        out["warm_check"][split] = rank_metrics(lambda u: item_emb @ user_vector(u), users, positives, excluded,
                                                dataset.item_num)
    out["model"] = config["model"]
    return out


# ----------------------------------------------------------------------------- report
def recbole_numbers(checkpoint_file: Path) -> dict:
    """RecBole's valid/test numbers of the same run, read from result.json / test_result.json if present."""
    run_dir = checkpoint_file.parent.parent
    numbers = {}
    result_file, test_file = run_dir / "result.json", run_dir / "test_result.json"
    if result_file.is_file():
        result = json.loads(result_file.read_text(encoding="utf-8"))
        numbers["valid"] = result.get("best_valid")
        if result.get("test"):
            numbers["test"] = result["test"]
    if "test" not in numbers and test_file.is_file():
        numbers["test"] = json.loads(test_file.read_text(encoding="utf-8"))["test"]
    return numbers


def print_table(title: str, rows: dict) -> None:
    """Print method rows with users, NDCG/Recall/MRR@10 and NDCG@20."""
    print(f"\n{title}")
    print(f"  {'method':24s} {'users':>5s} {'NDCG@10':>8s} {'Recall@10':>9s} {'MRR@10':>8s} {'NDCG@20':>8s}")
    for name, m in rows.items():
        print(f"  {name:24s} {m['users']:>5d} {m['ndcg@10']:8.4f} {m['recall@10']:9.4f} "
              f"{m['mrr@10']:8.4f} {m['ndcg@20']:8.4f}")


def main() -> None:
    """Parse options, evaluate baselines (and LightKG if a checkpoint is given), print and save."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="LightKG checkpoint (.pth); omit for baselines only")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="folder with lastfm1k.* files, cold_eval_pairs.tsv and cold_tracks.tsv")
    parser.add_argument("--splits", nargs="+", choices=("valid", "test"), default=["valid", "test"])
    parser.add_argument("--device", default="cpu", help="torch device for the forward pass (default cpu)")
    parser.add_argument("--tie-seeds", type=int, default=5, help="random tie-break orders for the baselines")
    parser.add_argument("--out", type=Path, help="output JSON (default: next to the checkpoint run folder)")
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    files = load_files(data_dir)
    print(f"Cold candidates: {len(files['cold_tracks']):,} tracks; cold pairs: "
          f"{(files['cold']['part'] == 'valid').sum():,} valid, {(files['cold']['part'] == 'test').sum():,} test",
          flush=True)
    report = {"data_dir": str(data_dir), "num_cold_candidates": len(files["cold_tracks"]),
              "command": sys.argv, "cold": {s: {} for s in args.splits}}
    baselines = baseline_results(files, args.splits, args.tie_seeds)
    for split in args.splits:
        report["cold"][split].update(baselines[split])

    if args.checkpoint:
        checkpoint_file = args.checkpoint.expanduser().resolve()
        lk = lightkg_results(files, checkpoint_file, data_dir, args.device, args.splits)
        report["checkpoint"] = str(checkpoint_file)
        report["model"] = lk["model"]
        for split in args.splits:
            report["cold"][split] = {"lightkg": lk["cold"][split], **report["cold"][split]}
        report["warm_check"] = {"ours": lk["warm_check"], "recbole": recbole_numbers(checkpoint_file)}
        out = args.out or checkpoint_file.parent.parent / "cold_result.json"
    else:
        out = args.out or PROJECT_ROOT / "runs" / "cold_baselines" / "cold_result.json"

    for split in args.splits:
        print_table(f"COLD tracks, {split} (ranking only cold tracks)", report["cold"][split])
    if args.checkpoint:
        print("\nWarm check (same ranking code vs RecBole; should match to ~4 decimals):")
        for split, ours in report["warm_check"]["ours"].items():
            theirs = (report["warm_check"]["recbole"].get(split) or {}).get("ndcg@10")
            shown = f"{theirs:.4f}" if theirs is not None else "n/a (no result.json/test_result.json)"
            print(f"  {split}: ours NDCG@10 {ours['ndcg@10']:.4f} ({ours['users']} users), RecBole {shown}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
