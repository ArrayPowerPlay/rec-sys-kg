#!/usr/bin/env python3
"""Stage 9 - export user and item vectors for the web backend to ``data/serving/vectors.npz``.

The web scores a track as ``user vector . track vector``, so it needs no PyTorch or RecBole.
Two sources produce the same file format:

``svd`` (stand-in while there is no LightKG checkpoint)
    Truncated SVD of the full interaction matrix. No knowledge graph is involved.
    Needs ``data/serving/catalog.db`` (stage 8)::

        uv run --project web/backend python scripts/09_export_vectors.py svd

``lightkg`` (the deployment model, D24)
    Loads a checkpoint and writes the vectors after propagation. Run it in the model
    environment ``envs/lightkg`` with ``PYTHONPATH=src``; CPU is enough::

        python scripts/09_export_vectors.py lightkg \\
            --checkpoint runs/lightkg/gpu/full_base_s2020/checkpoints/<file>.pth

Cold tracks get no vector: the web recommends them with the "artists you listen to" rule.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SERVING = ROOT / "data" / "serving"
DIMENSIONS = 64


def save(out: Path, users: list[str], user_vectors: np.ndarray, items: list[str], item_vectors: np.ndarray,
         meta: dict) -> None:
    """Validate the vectors and write them atomically."""
    assert user_vectors.shape[0] == len(users) and item_vectors.shape[0] == len(items)
    assert user_vectors.shape[1] == item_vectors.shape[1]
    if not (np.isfinite(user_vectors).all() and np.isfinite(item_vectors).all()):
        sys.exit("The vectors contain NaN or infinity; nothing was written.")
    meta |= {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "users": len(users), "items": len(items), "dimensions": int(item_vectors.shape[1])}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, user_tokens=np.array(users), user_vectors=user_vectors.astype(np.float32),
             item_tokens=np.array(items), item_vectors=item_vectors.astype(np.float32), meta=json.dumps(meta))
    os.replace(tmp, out)
    print(f"wrote {out}: {meta}", flush=True)


def export_svd(args: argparse.Namespace) -> None:
    """Factorise the degree-normalised user-item matrix of the catalog history."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import svds

    if not args.catalog.exists():
        sys.exit(f"{args.catalog} not found: run scripts/08_build_catalog.py first.")
    db = sqlite3.connect(args.catalog)
    users = [r[0] for r in db.execute("SELECT DISTINCT user_id FROM history ORDER BY user_id")]
    items = [r[0] for r in db.execute("SELECT id FROM tracks WHERE is_cold = 0 ORDER BY id")]
    user_index = {u: i for i, u in enumerate(users)}
    item_index = {t: i for i, t in enumerate(items)}
    rows, cols = [], []
    for user, track in db.execute("SELECT user_id, track_id FROM history"):
        rows.append(user_index[user])
        cols.append(item_index[track])
    db.close()
    rows, cols = np.array(rows), np.array(cols)
    user_degree = np.bincount(rows, minlength=len(users))
    item_degree = np.bincount(cols, minlength=len(items))
    values = 1.0 / np.sqrt(user_degree[rows] * item_degree[cols])
    matrix = coo_matrix((values, (rows, cols)), shape=(len(users), len(items))).tocsr()
    k = min(DIMENSIONS, min(matrix.shape) - 1)
    u, s, vt = svds(matrix, k=k, random_state=2020)
    root = np.sqrt(s)
    save(args.out, users, u * root, items, vt.T * root, {"source": "svd", "interactions": int(len(rows))})


def export_lightkg(args: argparse.Namespace) -> None:
    """Load a LightKG checkpoint and export the propagated user and item embeddings."""
    import torch
    from recbole.data import create_dataset, data_preparation

    sys.path.insert(0, str(ROOT / "src"))
    from rec_sys_kg.lightkg.full_matrix import LightKGFullMatrix
    from rec_sys_kg.lightkg.on_demand import LightKGOnDemand
    from rec_sys_kg.lightkg.on_demand_gpu import LightKGGpu
    from rec_sys_kg.lightkg.train import full_training_dataloader

    classes = {"LightKGGpu": LightKGGpu, "LightKGOnDemand": LightKGOnDemand, "LightKGFullMatrix": LightKGFullMatrix}
    checkpoint_file = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    config = checkpoint["config"]
    if config["model"] not in classes:
        sys.exit(f"{config['model']} is not a LightKG checkpoint.")
    # The full-data model has one .inter file; an evaluation run has the three benchmark files.
    full = not config["benchmark_filename"]
    data_dir = (args.data_dir or ROOT / "data" / "processed" / ("lastfm1k_full" if full else "lastfm1k")).resolve()
    config.final_config_dict["data_path"] = str(data_dir)
    config.final_config_dict["device"] = torch.device("cpu")
    config.final_config_dict["cos_loss"] = 0  # does not change the forward pass, but is costly to build

    argv, sys.argv = sys.argv, sys.argv[:1]  # RecBole parses sys.argv too
    try:
        dataset = create_dataset(config)
        train_data = full_training_dataloader(config, dataset) if full else data_preparation(config, dataset)[0]
    finally:
        sys.argv = argv
    uid, iid = dataset.uid_field, dataset.iid_field
    users = [str(t) for t in dataset.field2id_token[uid]]
    items = [str(t) for t in dataset.field2id_token[iid]]

    # id_mappings.json (written by the full-data run) proves the data folder is the one used in training.
    mapping_file = checkpoint_file.parent / "id_mappings.json"
    if mapping_file.exists():
        saved = json.loads(mapping_file.read_text(encoding="utf-8"))
        # Entities and relations matter too: a different order would scramble the propagation silently.
        differing = [f for f, tokens in saved.items() if [str(t) for t in dataset.field2id_token[f]] != tokens]
        if differing:
            sys.exit(f"The data in {data_dir} does not match {mapping_file} for {differing}; "
                     "use the data folder the model was trained on.")
        print(f"id mappings match the training run ({', '.join(saved)})", flush=True)
    elif full:
        sys.exit(f"{mapping_file} not found; copy it together with the checkpoint.")

    model = classes[config["model"]](config=config, dataset=train_data._dataset)
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    model.eval()
    model.test = True  # no message dropout
    with torch.no_grad():
        user_emb, entity_emb = model.forward()
    # Id 0 is RecBole's [PAD]; item ids are the first entity ids.
    n_users, n_items = dataset.user_num, dataset.item_num
    save(args.out, users[1:], user_emb[1:n_users].numpy(), items[1:], entity_emb[1:n_items].numpy(),
         {"source": "lightkg", "checkpoint": checkpoint_file.name, "full_data": full})


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=SERVING / "vectors.npz")
    sub = parser.add_subparsers(dest="source", required=True)
    svd = sub.add_parser("svd", help="stand-in vectors from the interaction matrix")
    svd.add_argument("--catalog", type=Path, default=SERVING / "catalog.db")
    lightkg = sub.add_parser("lightkg", help="vectors of a LightKG checkpoint")
    lightkg.add_argument("--checkpoint", type=Path, required=True)
    lightkg.add_argument("--data-dir", type=Path, help="data folder the checkpoint was trained on")
    args = parser.parse_args(argv)
    {"svd": export_svd, "lightkg": export_lightkg}[args.source](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
