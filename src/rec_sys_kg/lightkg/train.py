"""Train LightKG or a baseline (LightGCN, Pop) on the local Last.fm-1K files.

``--model`` picks the model (default ``lightkg``). Every model uses the same
data split, negative sampling, early stopping and full-ranking evaluation
(``configs/common/lastfm1k.yaml``) plus its own values
(``configs/<model>/lastfm1k.yaml``), so the results are comparable.

For LightKG, ``--implementation`` selects how the contrastive similarity is
computed: ``gpu`` for batch-wise similarity on the GPU (fast; needs a
large-memory GPU), ``on-demand`` for the same computation on CPU (very slow on
this catalog), or ``full`` to precompute the complete similarity matrix.

``--test-checkpoint FILE`` skips training and evaluates test once with a saved
checkpoint (used after a 1-seed screening run is chosen, see docs/TRAINING.md).
Each training run writes a machine-readable ``result.json`` in its run folder.
"""
from __future__ import annotations

import argparse
import json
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
from recbole.model.general_recommender import LightGCN, Pop
from recbole.trainer import KGTrainer
from recbole.utils import KGDataLoaderState, ModelType, get_trainer, init_logger, init_seed

from .full_matrix import LightKGFullMatrix
from .on_demand import LightKGOnDemand
from .on_demand_gpu import LightKGGpu


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "lastfm1k"
CONFIG_DIR = PROJECT_ROOT / "configs"
COMMON_CONFIG_FILE = CONFIG_DIR / "common" / "lastfm1k.yaml"
LIGHTKG_CLASSES = {"gpu": LightKGGpu, "on-demand": LightKGOnDemand, "full": LightKGFullMatrix}
BASELINE_CLASSES = {"lightgcn": LightGCN, "pop": Pop}
# Options that only make sense for LightKG (the KG model with a contrastive loss).
LIGHTKG_ONLY_OPTIONS = ("check_similarity", "no_ssl")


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
    """Define and parse the runner's command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("lightkg", "lightgcn", "pop"), default="lightkg",
                        help="model to train (default: lightkg). Baselines use the same split, "
                             "negatives, early stopping and evaluation as LightKG")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="folder containing lastfm1k.{train,valid,test}.inter, .kg and .link")
    parser.add_argument("--implementation", choices=("gpu", "on-demand", "full"), default="on-demand",
                        help="LightKG similarity implementation (default: on-demand; ignored by baselines)")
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
    parser.add_argument("--test-checkpoint", type=Path, metavar="FILE",
                        help="do not train: load this checkpoint (.pth) and evaluate test once. Pass the "
                             "same --model/--implementation/--set as the run that wrote it; a mismatch "
                             "with the configuration stored in the checkpoint is an error")
    args = parser.parse_args()
    if args.model != "lightkg":
        used = [f"--{name.replace('_', '-')}" for name in LIGHTKG_ONLY_OPTIONS if getattr(args, name)]
        if used:
            parser.error(f"{', '.join(used)} only apply to --model lightkg")
    if args.test_checkpoint and (args.evaluate_test or args.benchmark_batches or args.check_data
                                 or args.check_similarity or args.check_train_step):
        parser.error("--test-checkpoint cannot be combined with training, benchmark or check options")
    return args


def run_directory(args: argparse.Namespace) -> Path:
    """Return the folder for checkpoints and result.json of this run.

    LightKG keeps its historical layout ``runs/lightkg/<implementation>/<run-name>``
    (base runs already live there); baselines use ``runs/<model>/<run-name>``.
    Without ``--run-name`` all runs of a model share one folder.
    """
    if args.model == "lightkg":
        run_dir = PROJECT_ROOT / "runs" / "lightkg" / args.implementation
    else:
        run_dir = PROJECT_ROOT / "runs" / args.model
    if args.run_name:
        # One folder per run: parallel runs started in the same second would otherwise
        # write checkpoints with the same timestamped file name.
        run_dir = run_dir / re.sub(r"[^A-Za-z0-9._-]+", "_", args.run_name)
    return run_dir


def check_checkpoint_config(checkpoint_config, config, keys) -> None:
    """Stop if the checkpoint was trained with different values for `keys`.

    `keys` are the values that shape the model or the data (from the yaml files
    and ``--set``); paths, seeds, devices and logging options are not compared.
    """
    mismatches = []
    for key in sorted(keys):
        stored = checkpoint_config[key] if key in checkpoint_config else "<missing>"
        if stored != config[key]:
            mismatches.append(f"  {key}: checkpoint={stored!r}, now={config[key]!r}")
    if checkpoint_config["model"] != config["model"]:
        mismatches.append(f"  model: checkpoint={checkpoint_config['model']!r}, now={config['model']!r}")
    if mismatches:
        raise SystemExit("The checkpoint was trained with a different configuration; pass the same "
                         "--model/--implementation/--set as its run:\n" + "\n".join(mismatches))


def to_plain(value):
    """Convert RecBole results (OrderedDict of numpy floats) into JSON-friendly values."""
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main() -> None:
    """Build the config, load data and run the requested check, benchmark, training or test."""
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    required = [
        data_dir / "lastfm1k.train.inter",
        data_dir / "lastfm1k.valid.inter",
        data_dir / "lastfm1k.test.inter",
    ]
    if args.model == "lightkg":
        required += [data_dir / "lastfm1k.kg", data_dir / "lastfm1k.link"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("Missing required dataset files:\n  " + "\n  ".join(missing))

    run_dir = run_directory(args)
    if not args.test_checkpoint:
        run_dir.mkdir(parents=True, exist_ok=True)
    config_dict = {
        "data_path": str(data_dir.parent),
        "seed": args.seed,
        "checkpoint_dir": str(run_dir / "checkpoints"),
    }
    if args.wandb and not args.test_checkpoint:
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
    overrides = dict(parse_override(item) for item in args.set)
    config_dict.update(overrides)
    if args.train_batch_size:
        config_dict["train_batch_size"] = args.train_batch_size
    if args.negative_samples:
        config_dict["train_neg_sample_args"] = {"sample_num": args.negative_samples}

    # RecBole also parses sys.argv. Our runner's options have already been
    # parsed, so hide them from RecBole instead of emitting "unused args".
    runner_argv = sys.argv
    sys.argv = [runner_argv[0]]
    config_files = [COMMON_CONFIG_FILE, CONFIG_DIR / args.model / "lastfm1k.yaml"]
    try:
        if args.model == "lightkg":
            model_class = LIGHTKG_CLASSES[args.implementation]
        else:
            model_class = BASELINE_CLASSES[args.model]
        config = Config(
            model=model_class,
            dataset="lastfm1k",
            config_file_list=[str(path) for path in config_files],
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
        f"users={dataset.user_num:,}, items={dataset.item_num:,}"
        + (f", entities={dataset.entity_num:,}" if hasattr(dataset, "entity_num") else ""),
        flush=True,
    )
    if args.check_data:
        print("Data check complete; model was not constructed and no training was run.", flush=True)
        return

    # Same seeding for every model: initialise with 200 + (seed - 2020) like LightKG's
    # main.py, then train with the seed itself.
    init_seed((200 + args.seed - 2020) % 2**32, config["reproducibility"])  # modulo keeps any --seed valid for numpy
    model = model_class(config=config, dataset=train_data._dataset).to(config["device"])
    init_seed(args.seed, config["reproducibility"])
    is_kg_model = config["MODEL_TYPE"] == ModelType.KNOWLEDGE
    if args.model == "lightkg":
        print(
            f"Model: LightKG; implementation: {args.implementation}; device: {config['device']}; "
            f"contrastive loss: {config['cos_loss']}",
            flush=True,
        )
    else:
        print(f"Model: {config['model']}; device: {config['device']}", flush=True)

    trainer_class = KGTrainer if is_kg_model else get_trainer(config["MODEL_TYPE"], config["model"])

    if args.test_checkpoint:
        checkpoint_file = args.test_checkpoint.expanduser().resolve()
        checkpoint = torch.load(checkpoint_file, map_location=config["device"])
        yaml_keys = set()
        for path in config_files:
            yaml_keys |= set((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).keys())
        check_checkpoint_config(checkpoint["config"], config, yaml_keys | set(overrides))
        trainer = trainer_class(config, model)
        if hasattr(model, "test"):
            model.test = False  # LightKG: propagate embeddings from the loaded weights
        test_result = trainer.evaluate(test_data, load_best_model=True, model_file=str(checkpoint_file))
        print(f"Test metrics: {test_result}", flush=True)
        result_file = checkpoint_file.parent.parent / "test_result.json"
        result_file.write_text(json.dumps({
            "checkpoint": str(checkpoint_file),
            "command": sys.argv,
            "test": to_plain(test_result),
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {result_file}", flush=True)
        return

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
        if is_kg_model:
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
            f"negative_items={tuple(interaction[model.NEG_ITEM_ID].shape) if model.NEG_ITEM_ID in interaction.columns else None}, "
            f"loss={loss.item():.6f}, "
            "backward completed.",
            flush=True,
        )
        return

    trainer = trainer_class(config, model)

    if args.benchmark_batches:
        model.train()
        if is_kg_model:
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

    progress = {"epochs_run": 0, "best_epoch": None, "best_score": None}

    def after_epoch(epoch_idx, valid_score):
        """After each epoch's validation: track the best epoch and log LightKG's loss parts.

        The best epoch follows RecBole's rule (a score >= the best so far saves the
        checkpoint). LightKG also logs the mean BPR / contrastive terms (log file
        and W&B); baselines record no loss parts.
        """
        progress["epochs_run"] = epoch_idx + 1
        if progress["best_score"] is None or valid_score >= progress["best_score"]:
            progress["best_epoch"], progress["best_score"] = epoch_idx, valid_score
        if not hasattr(model, "pop_loss_parts"):
            return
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

    best_valid_score, best_valid_result = trainer.fit(train_data, valid_data, callback_fn=after_epoch)
    print(f"Best validation score: {best_valid_score}", flush=True)
    print(f"Best validation metrics: {best_valid_result}", flush=True)

    test_result = None
    if args.evaluate_test:
        # LightKG caches propagated embeddings and only recomputes them when
        # `model.test` is False. The last validation pass leaves the final
        # epoch's embeddings cached, so without this reset evaluate() would
        # score those instead of the best checkpoint it reloads. (RecBole's
        # LightGCN stores its cache in the checkpoint, so it needs no reset.)
        if hasattr(model, "test"):
            model.test = False
        test_result = trainer.evaluate(test_data)
        print(f"Test metrics: {test_result}", flush=True)
    else:
        print("Test was not evaluated. Use --evaluate-test only after selecting the model, "
              "or --test-checkpoint with this run's checkpoint.", flush=True)

    # Machine-readable summary next to the checkpoint, so results can be collected
    # without W&B. best_epoch counts from 0 like the W&B `train/epoch` axis.
    result = {
        "model": config["model"],
        "implementation": args.implementation if args.model == "lightkg" else None,
        "run_name": args.run_name,
        "seed": args.seed,
        "command": runner_argv,
        "overrides": to_plain(overrides),
        "checkpoint": trainer.saved_model_file,
        "best_epoch": progress["best_epoch"],
        "epochs_run": progress["epochs_run"],
        "best_valid_score": to_plain(best_valid_score),
        "best_valid": to_plain(best_valid_result),
        "test": to_plain(test_result),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {run_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
