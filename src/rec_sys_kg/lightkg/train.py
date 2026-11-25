"""Train a project-owned LightKG variant on local Last.fm-1K files.

Select ``gpu`` for batch-wise similarity computed on the GPU (fast; needs a
large-memory GPU), ``on-demand`` for the same computation on CPU (very slow on
this catalog), or ``full`` to precompute the complete similarity matrix.
"""
from __future__ import annotations

import argparse
from logging import getLogger
import os
import re
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import KGTrainer
from recbole.utils import KGDataLoaderState, init_logger, init_seed

from .full_matrix import LightKGFullMatrix
from .on_demand import LightKGOnDemand
from .on_demand_gpu import LightKGGpu


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "lastfm1k"
CONFIG_FILE = PROJECT_ROOT / "configs" / "lightkg" / "lastfm1k.yaml"


_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")
_RESERVED_OVERRIDES = {"seed": "--seed", "epochs": "--max-epochs", "data_path": "--data-dir",
                       "checkpoint_dir": "--run-name"}


def parse_override(text: str):
    """Parse one ``--set KEY=VALUE`` into ``(key, value)``.

    The value is read as YAML (so ``3``, ``0.001``, ``true`` and ``{sample_num: 5}``
    work), plus plain exponents such as ``1e-8`` which PyYAML would keep as text.
    Keys that have a dedicated option are rejected to avoid two sources of truth.
    """
    if "=" not in text:
        raise SystemExit(f"--set expects KEY=VALUE, got: {text!r}")
    key, raw = text.split("=", 1)
    key = key.strip()
    if key in _RESERVED_OVERRIDES:
        raise SystemExit(f"Use {_RESERVED_OVERRIDES[key]} instead of --set {key}=...")
    value = yaml.safe_load(raw)
    if isinstance(value, str) and _NUMBER.match(value.strip()):
        value = float(value)
    return key, value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="folder containing lastfm1k.{train,valid,test}.inter, .kg and .link")
    parser.add_argument("--implementation", choices=("gpu", "on-demand", "full"), default="on-demand",
                        help="similarity implementation (default: on-demand)")
    parser.add_argument("--benchmark-batches", type=int,
                        help="train N batches, print seconds per batch and the projected epoch time, then exit")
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
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override any config value from the YAML, repeatable, e.g. "
                             "--set learning_rate=0.001 --set layer=3 --set item_loss=1e-6")
    parser.add_argument("--seed", type=int, default=2020,
                        help="random seed (default 2020, the LightKG paper's value). Model "
                             "initialisation uses 200 + (seed - 2020), so the default matches LightKG")
    parser.add_argument("--wandb", action="store_true",
                        help="log per-epoch train loss and validation metrics to Weights & Biases "
                             "(set WANDB_MODE=offline on a machine without Internet, then `wandb sync` later)")
    parser.add_argument("--wandb-project", default="lightkg-lastfm1k",
                        help="W&B project name (default: lightkg-lastfm1k)")
    parser.add_argument("--run-name",
                        help="W&B run name, e.g. gpu-baseline-seed2020; makes runs easy to tell apart")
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
    if args.run_name:
        # One folder per run: parallel runs started in the same second would otherwise
        # write checkpoints with the same timestamped file name.
        run_dir = run_dir / re.sub(r"[^A-Za-z0-9._-]+", "_", args.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_dict = {
        "data_path": str(data_dir.parent),
        "seed": args.seed,
        "checkpoint_dir": str(run_dir / "checkpoints"),
    }
    if args.wandb:
        config_dict["log_wandb"] = True
        config_dict["wandb_project"] = args.wandb_project
        if args.run_name:
            # wandb.init() (called by RecBole's trainer) reads the run name from this variable.
            os.environ["WANDB_NAME"] = args.run_name
    if args.no_ssl:
        config_dict["cos_loss"] = 0
    # RecBole overwrites CUDA_VISIBLE_DEVICES with its `gpu_id` option (default
    # "0") before CUDA starts, so `CUDA_VISIBLE_DEVICES=2 python -m ...` would
    # silently land on physical GPU 0. Pass the caller's choice through instead.
    visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible_gpus:
        config_dict["gpu_id"] = visible_gpus
    for item in args.set:
        key, value = parse_override(item)
        config_dict[key] = value
    if args.train_batch_size:
        config_dict["train_batch_size"] = args.train_batch_size
    if args.negative_samples:
        config_dict["train_neg_sample_args"] = {"sample_num": args.negative_samples}

    # RecBole also parses sys.argv. Our runner's options have already been
    # parsed, so hide them from RecBole instead of emitting "unused args".
    runner_argv = sys.argv
    sys.argv = [runner_argv[0]]
    try:
        model_class = {"gpu": LightKGGpu, "on-demand": LightKGOnDemand, "full": LightKGFullMatrix}[args.implementation]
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

    init_seed((200 + args.seed - 2020) % 2**32, config["reproducibility"])  # modulo keeps any --seed valid for numpy
    model = model_class(config=config, dataset=train_data._dataset).to(config["device"])
    init_seed(args.seed, config["reproducibility"])
    print(
        f"Implementation: {args.implementation}; device: {config['device']}; "
        f"contrastive loss: {config['cos_loss']}",
        flush=True,
    )

    if args.check_similarity:
        if args.implementation not in ("on-demand", "gpu"):
            raise SystemExit("--check-similarity checks the on-demand and gpu implementations")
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

    if args.benchmark_batches:
        model.train()
        train_data.set_mode(KGDataLoaderState.RS)
        times = []
        for step, interaction in enumerate(train_data):
            if step >= args.benchmark_batches:
                break
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.time()
            interaction = interaction.to(config["device"])
            trainer.optimizer.zero_grad()
            loss = model.calculate_loss(interaction)
            loss.backward()
            trainer.optimizer.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.time() - start)
        steady = times[1:] or times  # first batch includes warm-up
        per_batch = sum(steady) / len(steady)
        batches = len(train_data)
        print(
            f"{len(steady)} batches: {per_batch:.3f} s/batch; epoch has {batches} batches "
            f"-> about {per_batch * batches / 60:.1f} min/epoch "
            f"({per_batch * batches * 100 / 3600:.1f} h for 100 epochs, excluding validation)",
            flush=True,
        )
        return


    logger = getLogger()

    def log_loss_parts(epoch_idx, valid_score):
        """After each epoch's validation: log the mean BPR / contrastive terms (log file and W&B)."""
        parts = model.pop_loss_parts()
        if not parts:
            return
        logger.info(
            "epoch %d loss parts (mean per batch): bpr=%.4f, contrastive_user=%.4f, contrastive_item=%.4f"
            % (epoch_idx, parts["bpr"], parts["contrastive_user"], parts["contrastive_item"])
        )
        if args.wandb:
            import wandb
            wandb.log({**{f"train/{k}": v for k, v in parts.items()}, "train_step": epoch_idx})

    best_valid_score, best_valid_result = trainer.fit(train_data, valid_data, callback_fn=log_loss_parts)
    print(f"Best validation score: {best_valid_score}", flush=True)
    print(f"Best validation metrics: {best_valid_result}", flush=True)

    if args.evaluate_test:
        # LightKG caches propagated embeddings and only recomputes them when
        # `model.test` is False. The last validation pass leaves the final
        # epoch's embeddings cached, so without this reset evaluate() would
        # score those instead of the best checkpoint it reloads.
        model.test = False
        test_result = trainer.evaluate(test_data)
        print(f"Test metrics: {test_result}", flush=True)
    else:
        print("Test was not evaluated. Use --evaluate-test only after selecting the model.", flush=True)


if __name__ == "__main__":
    main()
