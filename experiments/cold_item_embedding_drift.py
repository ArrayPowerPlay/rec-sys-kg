"""Decision gate for TASKS.md "Cold-item phát sinh sau khi deploy" (2026-12-08).

Question: do the raw (pre-propagation) entity embeddings of the 36,222 existing
cold tracks (in the KG via a performed_by edge, but with zero train interactions)
move away from random init during training, via indirect gradient through their
artist node? If they stay close to random init, the existing cold-item numbers
(EXPERIMENT_RESULTS.md section 3) can stand in for "edge added after training,
inference only, no retrain" without a new experiment. If they move clearly,
a new item-fold experiment is needed (see TASKS.md for the full branching).

Method: load the base_s2020 checkpoint's entity_embedding.weight (the raw
nn.Embedding table, untouched by GNN propagation) and compare the rows for
cold track entities against a freshly re-initialized embedding table of the
same shape (same xavier_uniform_initialization, same embedding_size=64, same
n_entities) -- i.e. what those same rows would look like if training had
never touched them. For a baseline of "how far training moves things that do
get direct gradient", the same comparison is run on warm (non-cold) item rows.

Usage:
    source envs/lightkg/.venv/bin/activate
    export PYTHONPATH="$PWD/src"
    python experiments/cold_item_embedding_drift.py \
        --checkpoint runs/lightkg/gpu/base_s2020/checkpoints/*.pth
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rec_sys_kg.lightkg.on_demand_gpu import LightKGGpu  # noqa: E402
from rec_sys_kg.lightkg.on_demand import LightKGOnDemand  # noqa: E402
from rec_sys_kg.lightkg.full_matrix import LightKGFullMatrix  # noqa: E402

CLASSES = {"LightKGGpu": LightKGGpu, "LightKGOnDemand": LightKGOnDemand, "LightKGFullMatrix": LightKGFullMatrix}


def row_norms(weight: np.ndarray, ids: np.ndarray) -> np.ndarray:
    return np.linalg.norm(weight[ids], axis=1)


def summarize(name: str, norms: np.ndarray) -> None:
    pct = np.percentile(norms, [5, 25, 50, 75, 95])
    print(f"{name:28s} n={len(norms):6d}  mean={norms.mean():.4f}  std={norms.std():.4f}  "
          f"p5/25/50/75/95={pct[0]:.4f}/{pct[1]:.4f}/{pct[2]:.4f}/{pct[3]:.4f}/{pct[4]:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="glob or path to a .pth checkpoint")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    matches = sorted(glob.glob(args.checkpoint))
    checkpoint_path = Path(matches[0] if matches else args.checkpoint)
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    from recbole.data import create_dataset, data_preparation
    from recbole.utils import init_seed

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    if config["model"] not in CLASSES:
        raise SystemExit(f"{config['model']} is not a LightKG checkpoint")
    config.final_config_dict["device"] = torch.device(args.device)

    runner_argv = sys.argv
    sys.argv = [runner_argv[0]]
    try:
        dataset = create_dataset(config)
        train_data, _, _ = data_preparation(config, dataset)
    finally:
        sys.argv = runner_argv

    # Reconstruct the exact starting point of training: train.py seeds with
    # 200 + (seed - 2020) mod 2**32 immediately before constructing the model
    # (see train.py around init_seed/model_class(...)), so replaying that same
    # call here reproduces the original random init row-for-row, not just a
    # same-distribution resample.
    seed = int(config["seed"])
    init_seed((200 + seed - 2020) % 2**32, config["reproducibility"])
    fresh = CLASSES[config["model"]](config=config, dataset=train_data._dataset).to(args.device)
    fresh_weight = fresh.entity_embedding.weight.detach().cpu().numpy()

    trained = CLASSES[config["model"]](config=config, dataset=train_data._dataset).to(args.device)
    trained.load_state_dict(checkpoint["state_dict"])
    trained_weight = trained.entity_embedding.weight.detach().cpu().numpy()

    entity_field = dataset.entity_field
    item_field = dataset.iid_field
    data_dir = Path(config["data_path"])
    import pandas as pd
    cold_tracks = pd.read_csv(data_dir / "cold_tracks.tsv", sep="\t", dtype=str)["entity_id"].tolist()
    cold_ids = np.asarray(dataset.token2id(entity_field, cold_tracks), dtype=np.int64)
    if np.any(cold_ids < dataset.item_num):
        raise SystemExit("Some cold tracks resolved to item ids; expected KG-only entity ids")

    all_item_tokens = [str(t) for t in dataset.field2id_token[item_field][1:]]
    warm_ids = np.asarray(dataset.token2id(entity_field, all_item_tokens), dtype=np.int64)

    print(f"Checkpoint: {checkpoint_path}")
    print(f"n_entities={trained_weight.shape[0]}  embedding_size={trained_weight.shape[1]}  "
          f"cold_tracks={len(cold_ids)}  warm_items={len(warm_ids)}\n")

    summarize("fresh init, cold rows", row_norms(fresh_weight, cold_ids))
    summarize("trained,    cold rows", row_norms(trained_weight, cold_ids))
    print()
    summarize("fresh init, warm rows", row_norms(fresh_weight, warm_ids))
    summarize("trained,    warm rows", row_norms(trained_weight, warm_ids))
    print()

    # fresh_weight is the exact row-for-row init this checkpoint's training started from
    # (same seed, same construction order as train.py), so this delta is real movement,
    # not just the gap between two independent random draws.
    cold_delta = np.linalg.norm(trained_weight[cold_ids] - fresh_weight[cold_ids], axis=1)
    warm_delta = np.linalg.norm(trained_weight[warm_ids] - fresh_weight[warm_ids], axis=1)
    summarize("|trained - init|, cold rows", cold_delta)
    summarize("|trained - init|, warm rows", warm_delta)
    print(f"\nmean |trained-init| ratio cold/warm: {cold_delta.mean() / warm_delta.mean():.4f}")
    print("(near 0 or small vs warm -> cold rows barely moved from random init during training;")
    print(" a sizeable fraction of warm's movement -> cold rows did pick up gradient via the KG.)")


if __name__ == "__main__":
    main()
