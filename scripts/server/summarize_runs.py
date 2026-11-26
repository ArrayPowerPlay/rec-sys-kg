"""Print one table of all finished training runs (reads runs/**/result.json).

Purpose: compare the screening runs and seeds without opening W&B. Every run of
`python -m rec_sys_kg.lightkg.train` (from the commit that added --model) writes
`result.json` next to its checkpoint folder; `--test-checkpoint` writes
`test_result.json`. This script lists them sorted by model and run name, with the
best valid NDCG@10, its epoch, the number of epochs run and test NDCG@10 if any.
Runs made before result.json existed (the three base_s* runs) are not listed;
their numbers are in docs/EXPERIMENT_RESULTS.md and docs/EXPERIMENT_LOG.md.

Usage (repo root, plain Python 3, no extra packages):
    python scripts/server/summarize_runs.py
    python scripts/server/summarize_runs.py --metric mrr@10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def load_runs(runs_dir: Path) -> list[dict]:
    """Collect result.json (and test_result.json if present) of every run folder."""
    rows = []
    for result_file in sorted(runs_dir.glob("**/result.json")):
        result = json.loads(result_file.read_text(encoding="utf-8"))
        test_file = result_file.parent / "test_result.json"
        if result.get("test") is None and test_file.is_file():
            result["test"] = json.loads(test_file.read_text(encoding="utf-8"))["test"]
            result["test_source"] = "--test-checkpoint"
        result["folder"] = str(result_file.parent.relative_to(runs_dir))
        rows.append(result)
    return rows


def main() -> None:
    """Print the summary table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--metric", default="ndcg@10", help="metric to show (default ndcg@10)")
    args = parser.parse_args()

    rows = load_runs(args.runs_dir)
    if not rows:
        print(f"No result.json under {args.runs_dir}")
        return
    header = f"{'folder':42s} {'seed':>5s} {'best ep':>7s} {'epochs':>6s} {'valid ' + args.metric:>14s} {'test ' + args.metric:>13s}  overrides"
    print(header)
    print("-" * len(header))
    for row in rows:
        valid = (row.get("best_valid") or {}).get(args.metric)
        test = (row.get("test") or {}).get(args.metric)
        overrides = " ".join(f"{k}={v}" for k, v in (row.get("overrides") or {}).items())
        print(f"{row['folder']:42s} {row.get('seed', ''):>5} {str(row.get('best_epoch')):>7s} "
              f"{str(row.get('epochs_run')):>6s} {valid if valid is not None else '-':>14} "
              f"{test if test is not None else '-':>13}  {overrides}")


if __name__ == "__main__":
    main()
