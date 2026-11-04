#!/usr/bin/env python3
"""Experiment: signal factor of artist-tag edges as a function of ``--top-tags`` (cumulative "keep top N").

Purpose
-------
THRESHOLD.md 4.3 reports the signal factor *by rank* of a tag inside an artist (rank 1: 1.67, rank 2: 1.62, ...),
i.e. exclusive bins, with an old unrecorded method and ``count >= 10``. The parameter itself is cumulative
("keep the N strongest tags of every artist"), so this script measures what the parameter really does:
for every N, build the KG tag edges with ``top_tags = N`` and report the signal factor of ALL edges that survive.

Method: identical to ``experiments/tag_count_signal.py`` (E1, method (b)); only the swept parameter differs.
Everything uses the TRAIN split of the eval variant only (no leakage).
1. For each N, rebuild the tag part of the eval KG like ``scripts/06_build_kg.py``: drop personal tags and merge
   spellings, keep ``count >= --min-tag-count`` (default: the KG config value, 5), keep the N strongest tags per
   artist, then drop tags with degree < KG_MIN_TAG_DEGREE (2) or degree / #artists > max_degree_frac.
2. Sample ``--sample`` tag edges (A, g); draw another artist B that also carries g.
3. Deviation of a pair = (#train users hearing both) / (n_A * n_B / N_users).
4. Control pair: A with B', B' in the same popularity decile as B, B' != A, B' does NOT carry tag g.
5. Signal factor = mean(deviation of linked pairs) / mean(deviation of control pairs); ``--repeats`` seeds,
   report mean and sample standard deviation.
Also reports edges, tags, artist coverage, train-pair coverage and tags per artist, plus the marginal edges
added by each step (N_prev -> N) so the cost/benefit of a larger N is visible.

Run:  uv run python experiments/top_tags_signal.py [--sample 3000] [--repeats 5] [--min-tag-count 5]
Output: experiments/results/top_tags_signal.json and a Markdown table on stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # reuse the helpers of the E1 script
sys.path.insert(0, str(HERE.parent / "scripts"))
from tag_count_signal import build_graph, load_inputs, measure  # noqa: E402
from common.config import KG_MIN_TAG_COUNT  # noqa: E402

TOP_N = [1, 2, 3, 4, 5, 6, 8, 10]  # Last.fm returns at most 10 tags, so 10 = no cap
RESULTS = HERE / "results"


def main() -> None:
    """Run the sweep over ``--top-tags`` values and print / save the table."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, default=3000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--min-tag-count", type=int, default=KG_MIN_TAG_COUNT)
    args = ap.parse_args()

    inp = load_inputs()
    n = inp["mat"].sum(axis=1)
    order = sorted((a for a in inp["artists"] if n[inp["aidx"][a]] > 0), key=lambda a: (n[inp["aidx"][a]], a))
    decile_of = {a: min(10 * i // len(order), 9) for i, a in enumerate(order)}
    deciles: dict[int, list[int]] = defaultdict(list)
    for a, d in decile_of.items():
        deciles[d].append(a)
    total_pairs = sum(inp["pairs_per_artist"].values())
    print(f"artists {len(inp['artists']):,}, users {inp['n_users']}, train pairs {total_pairs:,}, min_tag_count {args.min_tag_count}")

    rows = []
    for top_n in TOP_N:
        graph = build_graph(inp, args.min_tag_count, top_n)
        covered = {e[0] for e in graph["edges"]}
        factors, lin, ctl, used = [], [], [], []
        for seed in range(args.repeats):
            f, l, c, m = measure(inp, graph, deciles, decile_of, args.sample, seed)
            factors.append(f), lin.append(l), ctl.append(c), used.append(m)
        rows.append({
            "top_tags": top_n, "edges": len(graph["edges"]), "tags": len(graph["members"]),
            "artist_coverage": len(covered) / len(inp["artists"]),
            "train_pair_coverage": sum(inp["pairs_per_artist"].get(a, 0) for a in covered) / total_pairs,
            "tags_per_artist": len(graph["edges"]) / len(inp["artists"]),
            "factor_mean": float(np.mean(factors)), "factor_std": float(np.std(factors, ddof=1)) if args.repeats > 1 else 0.0,
            "linked_dev": float(np.mean(lin)), "control_dev": float(np.mean(ctl)), "pairs_per_round": int(np.mean(used)),
        })
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "top_tags_signal.json").write_text(json.dumps({"args": vars(args), "rows": rows}, indent=1))

    print("\n| top_tags | edges | +edges vs prev | tags | artist cov | train-pair cov | tags/artist | linked dev | control dev | factor (b) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    prev = 0
    for r in rows:
        print(f"| <= {r['top_tags']} | {r['edges']:,} | +{r['edges'] - prev:,} | {r['tags']} | {r['artist_coverage']:.1%} | "
              f"{r['train_pair_coverage']:.1%} | {r['tags_per_artist']:.2f} | {r['linked_dev']:.2f} | {r['control_dev']:.2f} | "
              f"{r['factor_mean']:.2f} ± {r['factor_std']:.2f} |")
        prev = r["edges"]


if __name__ == "__main__":
    main()
