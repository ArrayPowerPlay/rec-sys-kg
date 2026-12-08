"""Evaluate fold-in for users omitted from the model-training fold.

The checkpoint is trained only on seen users. This evaluator uses K held-out
train tracks as support, fits a temporary user vector with frozen item
embeddings, and ranks the seen-user warm catalog. Validation sweeps K and L2;
test requires the saved validation selection and evaluates only that setting.
Works with a LightKG checkpoint (item vectors = propagated KG entity
embeddings) or a plain LightGCN baseline checkpoint on the same fold (item
vectors = propagated item embeddings, no KG) -- see ``model_embeddings`` in
``eval_cold.py``. LightGCN fold-in on the same fold answers whether "beats
Pop" needs the KG at all, or just a GNN (TASKS.md).

Run after ``scripts/prepare_cold_user_fold.py`` and fold-specific GPU training:
    python -m rec_sys_kg.lightkg.eval_cold_user_lightkg --split valid \\
      --checkpoint runs/lightkg/gpu/colduser_f2026_s2020/checkpoints/LightKGGpu-....pth \\
      --model-data-dir data/processed/cold_user/fold_2026/lastfm1k \\
      --evaluation-dir data/processed/cold_user/fold_2026/evaluation --device cuda:0

Then run test once with ``--split test --selection-json PATH_FROM_VALID``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .eval_cold import METRIC_KEYS, model_embeddings, rank_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[3]
TOPK = (10, 20)
INTER_FIELDS = ["user_id:token", "item_id:token", "rating:float", "timestamp:float"]


def read_events(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", dtype={"user_id:token": str, "item_id:token": str})
    if list(frame.columns) != INTER_FIELDS:
        raise ValueError(f"Unexpected interaction schema in {path}: {list(frame.columns)}")
    frame["timestamp:float"] = pd.to_numeric(frame["timestamp:float"], errors="raise")
    return frame


def id_array(dataset, field: str, tokens: list[str]) -> np.ndarray:
    ids = np.asarray(dataset.token2id(field, tokens), dtype=np.int64)
    if np.any(ids == 0):
        missing = [token for token, idx in zip(tokens, ids) if idx == 0]
        raise ValueError(f"Unmapped {field} tokens (e.g. {missing[:5]})")
    return ids


def sha256_lines(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def make_profiles(train: pd.DataFrame, user_ids: list[str], candidate_set: set[str], k: int) -> dict[str, list[str]]:
    rows = train[train["user_id:token"].isin(user_ids)
                 & train["item_id:token"].isin(candidate_set)]
    rows = rows.sort_values(["user_id:token", "timestamp:float", "item_id:token"], kind="stable")
    return {user: group["item_id:token"].head(k).tolist()
            for user, group in rows.groupby("user_id:token", sort=False)}


def target_data(target: pd.DataFrame, histories: pd.DataFrame, candidates: list[str], k: int):
    candidate_pos = {item: i for i, item in enumerate(candidates)}
    candidate_set = set(candidate_pos)
    raw_pairs = len(target)
    target = target[target["item_id:token"].isin(candidate_set)]
    positives = {
        user: group["item_id:token"].map(candidate_pos).to_numpy(dtype=np.int64)
        for user, group in target.groupby("user_id:token", sort=False)
    }
    profile_rows = histories[histories["item_id:token"].isin(candidate_set)]
    profile_counts = profile_rows.groupby("user_id:token").size()
    users = sorted(user for user in positives if profile_counts.get(user, 0) >= k)
    positives = {user: positives[user] for user in users}
    excluded: dict[str, np.ndarray] = {}
    for user, group in profile_rows[profile_rows["user_id:token"].isin(users)].groupby("user_id:token"):
        positions = group["item_id:token"].map(candidate_pos).dropna().to_numpy(dtype=np.int64)
        if len(positions):
            excluded[user] = np.unique(positions)
    details = {
        "target_pairs_before_catalog_filter": int(raw_pairs),
        "target_pairs_in_catalog": int(len(target)),
        "target_catalog_coverage": float(len(target) / raw_pairs) if raw_pairs else None,
        "target_users_in_catalog": int(target["user_id:token"].nunique()),
        "users_with_at_least_k_profile_items": int(len(users)),
        "profile_size_k": int(k),
        "history_exclusion": "all holdout interactions before the target split are removed from candidates",
    }
    return users, positives, excluded, details


def metrics_with_tie_seeds(scores: dict[str, np.ndarray], users: list[str], positives: dict,
                           excluded: dict, n_candidates: int, tie_seeds: int) -> dict:
    repeats = []
    for seed in range(tie_seeds):
        rng = np.random.default_rng(seed)
        tie = rng.random(n_candidates) * 1e-10
        repeats.append(rank_metrics(lambda user, tie=tie: scores[user] + tie,
                                    users, positives, excluded, n_candidates))
    result = {"users": len(users), "tie_seeds": tie_seeds}
    for key in METRIC_KEYS:
        vals = np.asarray([row[key] for row in repeats], dtype=np.float64)
        result[key] = float(vals.mean())
        result[f"{key}_tie_std"] = float(vals.std(ddof=1)) if tie_seeds > 1 else 0.0
    return result


def fit_bpr_foldin(item_vectors, profile_ids: np.ndarray, l2: float, steps: int,
                   learning_rate: float, negative_samples: int, seed: int,
                   device: str) -> np.ndarray:
    """Optimize only temporary user vectors; all LightKG embeddings stay frozen."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    items = torch.as_tensor(item_vectors, dtype=torch.float32, device=device)
    support = torch.as_tensor(profile_ids, dtype=torch.long, device=device)
    positive = items[support]  # users x K x embedding_dim
    user_vectors = torch.nn.Parameter(positive.mean(dim=1).detach().clone())
    optimizer = torch.optim.Adam([user_vectors], lr=learning_rate)
    n_users, k, _ = positive.shape
    n_items = items.shape[0]

    for _ in range(steps):
        negatives = torch.randint(n_items, (n_users, k, negative_samples), device=device)
        # Candidate positions are zero-based with no padding. Avoid the user's
        # revealed positive support items when sampling BPR negatives.
        for _attempt in range(32):
            bad = (negatives.unsqueeze(-1) == support[:, None, None, :]).any(dim=-1)
            if not bad.any():
                break
            negatives[bad] = torch.randint(n_items, (int(bad.sum().item()),), device=device)
        bad = (negatives.unsqueeze(-1) == support[:, None, None, :]).any(dim=-1)
        if bad.any():
            raise RuntimeError("Could not sample negatives outside the support set")
        positive_scores = (user_vectors[:, None, :] * positive).sum(dim=-1)
        negative_vectors = items[negatives]
        negative_scores = (user_vectors[:, None, None, :] * negative_vectors).sum(dim=-1)
        loss = F.softplus(negative_scores - positive_scores.unsqueeze(-1)).mean()
        loss = loss + l2 * user_vectors.square().sum(dim=1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return user_vectors.detach().cpu().numpy()


def load_fold(model_data_dir: Path, evaluation_dir: Path):
    manifest_path = model_data_dir.parent / "fold_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Fold manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    heldout = pd.read_csv(evaluation_dir / "holdout_users.tsv", sep="\t", dtype=str)["user_id"].tolist()
    if sha256_lines(sorted(heldout)) != manifest["heldout_user_sha256"]:
        raise ValueError("Holdout user list does not match fold_manifest.json")
    for path in (evaluation_dir / "holdout_train.tsv", evaluation_dir / "holdout_valid.tsv",
                 evaluation_dir / "holdout_test.tsv"):
        if not path.is_file():
            raise FileNotFoundError(path)
    events = {split: read_events(evaluation_dir / f"holdout_{split}.tsv")
              for split in ("train", "valid", "test")}
    for split in ("train", "valid", "test"):
        model_split = read_events(model_data_dir / f"lastfm1k.{split}.inter")
        overlap = set(heldout) & set(model_split["user_id:token"])
        if overlap:
            raise ValueError(f"Holdout users leaked into model {split} (examples: {sorted(overlap)[:5]})")
    return manifest, heldout, events


def evaluate(args) -> dict:
    checkpoint_path = args.checkpoint.expanduser().resolve()
    model_data_dir = args.model_data_dir.expanduser().resolve()
    evaluation_dir = args.evaluation_dir.expanduser().resolve()
    manifest, heldout, holdout_events = load_fold(model_data_dir, evaluation_dir)
    dataset, _seen_user_vectors, entity_vectors, config, is_kg_model = model_embeddings(
        checkpoint_path, model_data_dir, args.device
    )
    item_field = dataset.iid_field
    candidates = [str(token) for token in dataset.field2id_token[item_field][1:]]
    candidate_set = set(candidates)
    item_ids = id_array(dataset, item_field, candidates)
    if is_kg_model:
        entity_field = dataset.entity_field
        entity_ids = id_array(dataset, entity_field, candidates)
        if not np.array_equal(item_ids, entity_ids):
            raise ValueError("LightKG item/entity IDs for fold catalog do not align")
        item_vectors = entity_vectors[entity_ids]
    else:
        # Plain baseline (e.g. LightGCN): entity_vectors are already item embeddings.
        item_vectors = entity_vectors[item_ids]
    candidate_pos = {item: i for i, item in enumerate(candidates)}
    if len(candidates) <= max(TOPK):
        raise ValueError(f"Fold catalog has only {len(candidates)} items; cannot rank top-{max(TOPK)}")

    kg = pd.read_csv(model_data_dir / "lastfm1k.kg", sep="\t", dtype=str)
    performed = kg[kg["relation_id:token"] == "performed_by"].drop_duplicates("head_id:token")
    artist_of = performed.set_index("head_id:token")["tail_id:token"]
    missing_artist = candidate_set - set(artist_of.index)
    if missing_artist:
        raise ValueError(f"{len(missing_artist)} candidate items lack a performed_by edge")
    candidate_artists = np.asarray([artist_of[item] for item in candidates], dtype=object)
    artist_positions: dict[str, np.ndarray] = {
        artist: np.flatnonzero(candidate_artists == artist)
        for artist in pd.unique(candidate_artists)
    }
    model_train = read_events(model_data_dir / "lastfm1k.train.inter")
    pop_counts = model_train["item_id:token"].value_counts()
    pop_scores = np.asarray([float(pop_counts.get(item, 0)) for item in candidates], dtype=np.float64)

    split = args.split
    target = holdout_events[split]
    prior = holdout_events["train"] if split == "valid" else pd.concat(
        [holdout_events["train"], holdout_events["valid"]], ignore_index=True
    )
    output: dict = {
        "split": split,
        "checkpoint": str(checkpoint_path),
        "model": config["model"],
        "model_data_dir": str(model_data_dir),
        "evaluation_dir": str(evaluation_dir),
        "split_seed": manifest["split_seed"],
        "eligible_users_after_original_kcore": manifest["eligible_users_after_original_kcore"],
        "heldout_users": len(heldout),
        "catalog_items": len(candidates),
        "candidate_protocol": "seen-user train catalog; all previously listened fold-user tracks excluded from ranking",
        "results": {},
    }

    if split == "valid":
        selected: dict | None = None
        max_profile_k = max(args.profile_sizes)
        max_profiles = make_profiles(holdout_events["train"], heldout, candidate_set, max_profile_k)
        valid_target_users = set(
            target.loc[target["item_id:token"].isin(candidate_set), "user_id:token"]
        )
        common_valid_users = {
            user for user in valid_target_users
            if len(max_profiles.get(user, [])) >= max_profile_k
        }
        if not common_valid_users:
            raise ValueError(f"No validation users have {max_profile_k} profile items and warm targets")
        for k in args.profile_sizes:
            if k < 1:
                raise ValueError("profile sizes must be positive")
            profiles = make_profiles(holdout_events["train"], heldout, candidate_set, k)
            users, positives, excluded, detail = target_data(target, prior, candidates, k)
            users = [user for user in users if user in common_valid_users]
            positives = {user: positives[user] for user in users}
            excluded = {user: excluded[user] for user in users if user in excluded}
            detail["common_users_across_profile_sizes"] = len(common_valid_users)
            if not users:
                output["results"][f"k{k}"] = {"details": detail, "methods": {}}
                continue
            profile_users = [user for user in users if len(profiles.get(user, [])) >= k]
            users = profile_users
            positives = {u: positives[u] for u in users}
            excluded = {u: excluded[u] for u in users if u in excluded}
            if not users:
                output["results"][f"k{k}"] = {
                    "details": detail,
                    "methods": {},
                    "status": "no users have K profile items in fold catalog",
                }
                continue
            profile_tokens = {u: profiles[u][:k] for u in users}
            profile_ids = np.asarray([[candidate_pos[item] for item in profile_tokens[u]]
                                      for u in users], dtype=np.int64)
            profile_artists = {
                user: pd.Series([artist_of[item] for item in profile_tokens[user]]).value_counts()
                for user in users
            }
            methods: dict[str, dict] = {}

            pop_by_user = {u: pop_scores.copy() for u in users}
            methods["popularity_k0"] = metrics_with_tie_seeds(
                pop_by_user, users, positives, excluded, len(candidates), args.tie_seeds
            )

            affinity_by_user = {}
            for user in users:
                scores = np.zeros(len(candidates), dtype=np.float64)
                for artist, count in profile_artists[user].items():
                    scores[artist_positions[artist]] = np.log1p(float(count))
                affinity_by_user[user] = scores
            methods[f"artist_affinity_k{k}"] = metrics_with_tie_seeds(
                affinity_by_user, users, positives, excluded, len(candidates), args.tie_seeds
            )

            mean_user_vectors = item_vectors[profile_ids].mean(axis=1)
            mean_by_user = {user: item_vectors @ vector
                            for user, vector in zip(users, mean_user_vectors)}
            methods[f"lightkg_mean_k{k}"] = metrics_with_tie_seeds(
                mean_by_user, users, positives, excluded, len(candidates), args.tie_seeds
            )

            bpr_rows = {}
            for l2 in args.l2_grid:
                user_vectors = fit_bpr_foldin(
                    item_vectors, profile_ids, l2, args.steps, args.learning_rate,
                    args.negative_samples, args.seed, args.device
                )
                scores = {user: item_vectors @ vector for user, vector in zip(users, user_vectors)}
                metrics = metrics_with_tie_seeds(
                    scores, users, positives, excluded, len(candidates), args.tie_seeds
                )
                metrics.update({"profile_k": k, "l2": float(l2), "steps": args.steps,
                                "foldin_learning_rate": args.learning_rate,
                                "negative_samples": args.negative_samples})
                bpr_rows[str(l2)] = metrics
                candidate_selection = {"profile_k": k, "l2": float(l2), "method": "lightkg_bpr_foldin",
                                       "valid_ndcg@10": metrics["ndcg@10"]}
                if selected is None or candidate_selection["valid_ndcg@10"] > selected["valid_ndcg@10"]:
                    selected = candidate_selection
            methods["lightkg_bpr_foldin"] = bpr_rows
            output["results"][f"k{k}"] = {"details": detail, "methods": methods}

        if selected is None:
            raise ValueError("No valid fold-in configuration could be evaluated")
        output["selected_by_valid"] = selected
        selection_path = args.selection_out or args.out.with_name("cold_user_lightkg_selection.json")
        selection_record = {
            "checkpoint": str(checkpoint_path),
            "model_data_dir": str(model_data_dir),
            "evaluation_dir": str(evaluation_dir),
            "fold_manifest": str(model_data_dir.parent / "fold_manifest.json"),
            "split_seed": manifest["split_seed"],
            "selection": selected,
            "fit_parameters": {"steps": args.steps, "learning_rate": args.learning_rate,
                                "negative_samples": args.negative_samples, "seed": args.seed},
            "selected_on": "holdout valid only; test not accessed for selection",
        }
        selection_path.parent.mkdir(parents=True, exist_ok=True)
        selection_path.write_text(json.dumps(selection_record, indent=2) + "\n", encoding="utf-8")
        output["selection_json"] = str(selection_path.resolve())
    else:
        selection_path = args.selection_json.expanduser().resolve()
        selection_record = json.loads(selection_path.read_text(encoding="utf-8"))
        if Path(selection_record["checkpoint"]).resolve() != checkpoint_path:
            raise ValueError("Validation selection was produced by a different checkpoint")
        if Path(selection_record["model_data_dir"]).resolve() != model_data_dir:
            raise ValueError("Validation selection was produced from a different fold dataset")
        selected = selection_record["selection"]
        k, l2 = int(selected["profile_k"]), float(selected["l2"])
        profiles = make_profiles(holdout_events["train"], heldout, candidate_set, k)
        users, positives, excluded, detail = target_data(target, prior, candidates, k)
        users = [u for u in users if len(profiles.get(u, [])) >= k]
        if not users:
            raise ValueError(f"No test users have both targets and {k} profile items in the fold catalog")
        positives = {u: positives[u] for u in users}
        excluded = {u: excluded[u] for u in users if u in excluded}
        profile_tokens = {u: profiles[u][:k] for u in users}
        profile_ids = np.asarray([[candidate_pos[item] for item in profile_tokens[u]]
                                  for u in users], dtype=np.int64)
        artists = {u: pd.Series([artist_of[item] for item in profile_tokens[u]]).value_counts()
                   for u in users}
        methods = {"popularity_k0": {u: pop_scores.copy() for u in users}}
        affinity = {}
        means = {}
        for user, counts in artists.items():
            scores = np.zeros(len(candidates), dtype=np.float64)
            for artist, count in counts.items():
                scores[artist_positions[artist]] = np.log1p(float(count))
            affinity[user] = scores
        mean_vectors = item_vectors[profile_ids].mean(axis=1)
        for user, vector in zip(users, mean_vectors):
            means[user] = item_vectors @ vector
        bpr_vectors = fit_bpr_foldin(
            item_vectors, profile_ids, l2, int(selection_record["fit_parameters"]["steps"]),
            float(selection_record["fit_parameters"]["learning_rate"]),
            int(selection_record["fit_parameters"]["negative_samples"]),
            int(selection_record["fit_parameters"]["seed"]), args.device
        )
        bpr = {user: item_vectors @ vector for user, vector in zip(users, bpr_vectors)}
        result_methods = {
            "popularity_k0": metrics_with_tie_seeds(methods["popularity_k0"], users, positives,
                                                     excluded, len(candidates), args.tie_seeds),
            f"artist_affinity_k{k}": metrics_with_tie_seeds(affinity, users, positives,
                                                              excluded, len(candidates), args.tie_seeds),
            f"lightkg_mean_k{k}": metrics_with_tie_seeds(means, users, positives,
                                                           excluded, len(candidates), args.tie_seeds),
            "lightkg_bpr_foldin_selected": metrics_with_tie_seeds(bpr, users, positives,
                                                                   excluded, len(candidates), args.tie_seeds),
        }
        output["selection_json"] = str(selection_path)
        output["selected_from_valid"] = selected
        output["details"] = detail
        output["results"] = result_methods

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"COLD-USER LightKG {split}: fold={manifest['split_seed']}, catalog={len(candidates):,}")
    if split == "valid":
        print(f"Selected on valid: {output['selected_by_valid']}")
    print(f"Wrote {args.out}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-data-dir", type=Path, required=True,
                        help="fold's lastfm1k directory used to train this checkpoint")
    parser.add_argument("--evaluation-dir", type=Path, required=True,
                        help="fold's separate holdout profile/target directory")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile-sizes", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--l2-grid", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--negative-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026,
                        help="seed for fold-in negative sampling, distinct from split/train seeds")
    parser.add_argument("--tie-seeds", type=int, default=5)
    parser.add_argument("--selection-json", type=Path,
                        help="required on test: selection artifact written by --split valid")
    parser.add_argument("--selection-out", type=Path,
                        help="valid-only selection artifact path")
    parser.add_argument("--out", type=Path,
                        help="output JSON (defaults beside the run folder)")
    args = parser.parse_args()
    if args.split == "test" and not args.selection_json:
        parser.error("--split test requires --selection-json from a completed valid run")
    if args.split == "valid" and args.selection_json:
        parser.error("--selection-json is only used with --split test")
    if not args.profile_sizes or any(k < 1 for k in args.profile_sizes):
        parser.error("profile sizes must be positive")
    if not args.l2_grid or any(v < 0 for v in args.l2_grid):
        parser.error("l2-grid values must be nonnegative")
    if min(args.steps, args.negative_samples, args.tie_seeds) < 1 or args.learning_rate <= 0:
        parser.error("steps, negative-samples and tie-seeds must be positive; learning-rate must be > 0")
    if args.out is None:
        run_dir = args.checkpoint.expanduser().resolve().parent.parent
        args.out = run_dir / f"cold_user_lightkg_{args.split}.json"
    if args.split == "test" and not args.selection_json.expanduser().is_file():
        parser.error(f"selection file does not exist: {args.selection_json}")
    evaluate(args)


if __name__ == "__main__":
    main()
