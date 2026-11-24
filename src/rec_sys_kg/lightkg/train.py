"""Train a project-owned LightKG variant on local Last.fm-1K files.

Select ``on-demand`` for batch-wise similarity (recommended for this catalog)
or ``full`` to precompute the complete similarity matrix for comparison.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import KGTrainer
from recbole.utils import KGDataLoaderState, init_logger, init_seed

from .full_matrix import LightKGFullMatrix
from .on_demand import LightKGOnDemand


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "lastfm1k"
CONFIG_FILE = PROJECT_ROOT / "configs" / "lightkg" / "lastfm1k.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="folder containing lastfm1k.{train,valid,test}.inter, .kg and .link")
    parser.add_argument("--implementation", choices=("on-demand", "full"), default="on-demand",
                        help="similarity implementation (default: on-demand)")
    parser.add_argument("--check-data", action="store_true",
                        help="load and report dataset/splits without constructing or training the model")
    parser.add_argument("--check-similarity", action="store_true",
                        help="verify small on-demand similarity blocks against direct sparse row products")
    parser.add_argument("--check-train-step", action="store_true",
                        help="run one forward/backward batch and exit (use a small batch for a smoke check)")
    parser.add_argument("--no-ssl", action="store_true",
                        help="disable contrastive loss for a first memory-safe baseline run")
    parser.add_argument("--max-epochs", type=int, default=100,
                        help="maximum epochs; validation early stopping can stop training sooner")
    parser.add_argument("--train-batch-size", type=int,
                        help="override RecBole train batch size for a smoke run")
    parser.add_argument("--negative-samples", type=int,
                        help="override negative samples per positive for a smoke run")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="evaluate test after training; leave off during hyperparameter selection")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    required = [
        data_dir / "lastfm1k.train.inter",
        data_dir / "lastfm1k.valid.inter",
        data_dir / "lastfm1k.test.inter",
        data_dir / "lastfm1k.kg",
        data_dir / "lastfm1k.link",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("Missing required dataset files:\n  " + "\n  ".join(missing))

    run_dir = PROJECT_ROOT / "runs" / "lightkg" / args.implementation
    run_dir.mkdir(parents=True, exist_ok=True)
    config_dict = {
        "data_path": str(data_dir.parent),
        "seed": 2020,
        "checkpoint_dir": str(run_dir / "checkpoints"),
    }
    if args.no_ssl:
        config_dict["cos_loss"] = 0
    if args.train_batch_size:
        config_dict["train_batch_size"] = args.train_batch_size
    if args.negative_samples:
        config_dict["train_neg_sample_args"] = {"sample_num": args.negative_samples}

    # RecBole also parses sys.argv. Our runner's options have already been
    # parsed, so hide them from RecBole instead of emitting "unused args".
    runner_argv = sys.argv
    sys.argv = [runner_argv[0]]
    try:
        model_class = LightKGOnDemand if args.implementation == "on-demand" else LightKGFullMatrix
        config = Config(
            model=model_class,
            dataset="lastfm1k",
            config_file_list=[str(CONFIG_FILE)],
            config_dict=config_dict,
        )
    finally:
        sys.argv = runner_argv
    config["epochs"] = args.max_epochs
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)

    dataset = create_dataset(config)
    print(f"Dataset loaded: {dataset}", flush=True)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    print(
        "Splits loaded: "
        f"train={len(train_data._dataset.inter_feat):,} interactions, "
        f"valid={len(valid_data._dataset.inter_feat):,}, "
        f"test={len(test_data._dataset.inter_feat):,}; "
        f"users={dataset.user_num:,}, items={dataset.item_num:,}, entities={dataset.entity_num:,}",
        flush=True,
    )
    if args.check_data:
        print("Data check complete; model was not constructed and no training was run.", flush=True)
        return

    init_seed(200, config["reproducibility"])
    model = model_class(config=config, dataset=train_data._dataset).to(config["device"])
    init_seed(2020, config["reproducibility"])
    print(
        f"Implementation: {args.implementation}; device: {config['device']}; "
        f"contrastive loss: {config['cos_loss']}",
        flush=True,
    )

    if args.check_similarity:
        if args.implementation != "on-demand":
            raise SystemExit("--check-similarity currently checks the on-demand implementation")
        if config["cos_loss"] == 0:
            raise SystemExit("--check-similarity requires contrastive loss; omit --no-ssl")
        adjacency, _ = model.Similarity_adjacency
        user_nodes = torch.arange(1, min(dataset.user_num, 9), device=config["device"])
        item_count = min(dataset.item_num - 1, 16)
        if len(user_nodes) < 2 or item_count < 4:
            raise SystemExit("Not enough users/items to check similarity blocks")
        split = item_count // 2
        item_nodes_a = torch.arange(1, split + 1, device=config["device"]) + dataset.user_num
        item_nodes_b = torch.arange(split + 1, item_count + 1, device=config["device"]) + dataset.user_num

        def check_block(nodes_a, nodes_b):
            actual = model._similarity_block(nodes_a, nodes_b).detach().cpu().numpy()
            degree = model.Degree.detach().cpu().numpy()
            ids_a = nodes_a.detach().cpu().numpy()
            ids_b = nodes_b.detach().cpu().numpy()
            expected = []
            for i in ids_a:
                row_i = adjacency.getrow(int(i))
                row_expected = []
                for j in ids_b:
                    two_hop = float(row_i.multiply(adjacency.getrow(int(j))).sum())
                    direct = float(adjacency[int(i), int(j)])
                    row_expected.append(1.0 - (two_hop + direct) * degree[i] * degree[j])
                expected.append(row_expected)
            expected = np.asarray(expected, dtype=np.float32)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

        check_block(user_nodes, user_nodes)
        check_block(item_nodes_a, item_nodes_b)
        print("Similarity block check passed for sampled user-user and item-item pairs.", flush=True)
        return

    if args.check_train_step:
        model.train()
        train_data.set_mode(KGDataLoaderState.RS)
        interaction = next(iter(train_data)).to(config["device"])
        model.zero_grad(set_to_none=True)
        loss = model.calculate_loss(interaction)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite train loss in smoke batch: {loss.item()}")
        loss.backward()
        print(
            f"One training batch passed: rows={len(interaction)}, "
            f"users={tuple(interaction[model.USER_ID].shape)}, "
            f"positive_items={tuple(interaction[model.ITEM_ID].shape)}, "
            f"negative_items={tuple(interaction[model.NEG_ITEM_ID].shape)}, "
            f"loss={loss.item():.6f}, "
            "backward completed.",
            flush=True,
        )
        return

    trainer = KGTrainer(config, model)
    best_valid_score, best_valid_result = trainer.fit(train_data, valid_data)
    print(f"Best validation score: {best_valid_score}", flush=True)
    print(f"Best validation metrics: {best_valid_result}", flush=True)

    if args.evaluate_test:
        test_result = trainer.evaluate(test_data)
        print(f"Test metrics: {test_result}", flush=True)
    else:
        print("Test was not evaluated. Use --evaluate-test only after selecting the model.", flush=True)


if __name__ == "__main__":
    main()
