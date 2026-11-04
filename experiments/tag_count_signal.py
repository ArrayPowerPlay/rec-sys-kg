#!/usr/bin/env python3
"""Experiment: signal factor of artist-tag edges as a function of ``--min-tag-count`` (cumulative ">= t").

Purpose
-------
Re-measures how good the artist-tag edges are when the KG is built with ``min_tag_count = t`` and decides
where to put the threshold. It replaces the old exclusive bins (1-2, 3-4, ...) of THRESHOLD.md 4.2 with the
rows that match what the threshold really does ("keep every tag with count >= t").

Method (everything uses the TRAIN split of the eval variant only -> no leakage)
-------------------------------------------------------------------------------
1. For each threshold t, rebuild the tag part of the eval KG exactly like ``scripts/06_build_kg.py``:
   drop personal tags + merge spellings, keep ``count >= t``, keep the ``top_tags`` strongest per artist,
   then drop tags with degree < ``KG_MIN_TAG_DEGREE`` (2) or degree / #artists > ``max_degree_frac``.
   The surviving (artist, tag) pairs are the tag edges; two artists are "linked" when they share a tag.
2. Sample ``--sample`` tag edges (A, g) at random. For each, draw one other artist B that also carries g
   (both A and B passed the threshold, because both are in the graph for t).
3. Co-listen deviation of a pair = (#users who heard both in train) / (n_A * n_B / N), where n_X = #train
   users of X and N = #train users. 1.0 means "as many as chance"; popularity is not removed yet.
4. Control pair for every linked pair (A, B): A with B', a random artist that (i) is in the same popularity
   decile as B (deciles of n_X over all KG artists), (ii) is not A and (iii) does NOT carry tag g.
5. Signal factor, method (b) = mean(deviation of linked pairs) / mean(deviation of control pairs)
   (ratio of the two averages, not an average of per-pair ratios, so tiny denominators cannot dominate).
6. Repeat with ``--repeats`` different seeds; report mean and standard deviation over the repeats.

Also reports, for each t: #edges, #tags, artist coverage (artists with >= 1 tag edge), train-pair coverage
(share of train (user, track) pairs whose artist has >= 1 tag edge) and mean tags per artist.

Run:  uv run python experiments/tag_count_signal.py [--sample 3000] [--repeats 5]
Output: experiments/results/tag_count_signal.json and a Markdown table on stdout.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common.config import (CRAWL_CACHE, INTERIM, KG_MAX_TAG_DEGREE_FRAC, KG_MIN_TAG_DEGREE, KG_TOP_TAGS)  # noqa: E402
from common.text_norm import is_personal_tag, tag_key  # noqa: E402

THRESHOLDS = [1, 3, 5, 10, 15, 20, 30, 40, 70]
RESULTS = Path(__file__).resolve().parent / "results"


def select_tags(raw: list, min_count: int, top_n: int) -> list[tuple[str, int]]:
    """Return the (tag key, count) pairs one artist keeps: drop personal tags, merge spellings (max count), count >= min_count, top-N."""
    best: dict[str, int] = {}
    for name, count in raw:
        k = tag_key(name)
        if count >= min_count and k and not is_personal_tag(name):
            best[k] = max(best.get(k, 0), count)
    return sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]


def load_inputs() -> dict:
    """Load the eval KG artists, their train listeners (boolean artist x user matrix) and the raw tag cache."""
    con = duckdb.connect()
    crawl = INTERIM / "stage4_crawl_tracks.parquet"
    artists = [r[0] for r in con.execute(
        f"SELECT DISTINCT artist_id FROM read_parquet('{crawl}') WHERE in_eval OR is_cold OR is_cold_full ORDER BY 1").fetchall()]
    train = con.execute(
        f"SELECT DISTINCT user_id, artist_id FROM read_parquet('{INTERIM / 'stage3_eval_train.parquet'}')").fetchall()
    pair_rows = con.execute(
        f"SELECT artist_id, count(*) FROM read_parquet('{INTERIM / 'stage3_eval_train.parquet'}') GROUP BY 1").fetchall()
    users = sorted({u for u, _ in train})
    uidx = {u: i for i, u in enumerate(users)}
    aidx = {a: i for i, a in enumerate(artists)}
    mat = np.zeros((len(artists), len(users)), dtype=bool)
    for u, a in train:
        if a in aidx:
            mat[aidx[a], uidx[u]] = True
    tags = {}
    for key, payload in sqlite3.connect(CRAWL_CACHE).execute("SELECT key, payload FROM cache WHERE kind='artist_tags'"):
        tags[key] = json.loads(payload)
    return {"artists": artists, "aidx": aidx, "mat": mat, "n_users": len(users), "tags": tags,
            "pairs_per_artist": {a: c for a, c in pair_rows}}


def build_graph(inp: dict, t: int, top_n: int = KG_TOP_TAGS) -> dict:
    """Rebuild the tag edges of the eval KG for ``min_tag_count = t`` and ``top_n`` tags per artist; return members per tag and edge list."""
    artists = inp["artists"]
    per_artist = {a: select_tags(inp["tags"].get(a, []), t, top_n) for a in artists}
    deg = Counter(k for tags in per_artist.values() for k, _ in tags)
    cap = KG_MAX_TAG_DEGREE_FRAC * len(artists)
    keep = {k for k, d in deg.items() if d >= KG_MIN_TAG_DEGREE and d <= cap}
    members: dict[str, list[int]] = defaultdict(list)
    edges = []
    for a, tags in per_artist.items():
        for k, c in tags:
            if k in keep:
                members[k].append(a)
                edges.append((a, k, c))
    return {"members": members, "edges": edges}


def deviations(inp: dict, a_ids: list[int], b_ids: list[int]) -> np.ndarray:
    """Co-listen deviation for many (A, B) pairs: observed shared train users / (n_A * n_B / N)."""
    ai = np.array([inp["aidx"][a] for a in a_ids])
    bi = np.array([inp["aidx"][b] for b in b_ids])
    mat = inp["mat"]
    co = (mat[ai] & mat[bi]).sum(axis=1)
    n = mat.sum(axis=1)
    return co / (n[ai] * n[bi] / inp["n_users"])


def measure(inp: dict, graph: dict, deciles: dict[int, list[int]], decile_of: dict[int, int],
            sample: int, seed: int, lo: int = 0, hi: int = 100) -> tuple[float, float, float, int]:
    """One sampling round (only edges whose count is in [lo, hi]): return (factor, mean linked deviation, mean control deviation, #pairs)."""
    rng = random.Random(seed)
    usable = {a for a, n in zip(inp["artists"], inp["mat"].sum(axis=1)) if n > 0}
    edges = [e for e in graph["edges"] if e[0] in usable and lo <= e[2] <= hi]
    rng.shuffle(edges)
    a_list, b_list, c_list = [], [], []
    for a, g, _ in edges:
        if len(a_list) >= sample:
            break
        others = [m for m in graph["members"][g] if m != a and m in usable]
        if not others:
            continue
        b = rng.choice(others)
        banned = set(graph["members"][g])
        pool = deciles[decile_of[b]]
        for _ in range(100):  # rejection sampling; the pool is always much larger than the banned set
            c = rng.choice(pool)
            if c != a and c not in banned:
                break
        else:
            continue
        a_list.append(a)
        b_list.append(b)
        c_list.append(c)
    linked = deviations(inp, a_list, b_list).mean()
    control = deviations(inp, a_list, c_list).mean()
    return linked / control, linked, control, len(a_list)


def main() -> None:
    """Run the experiment for every threshold and print / save the table."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, default=3000)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    inp = load_inputs()
    n = inp["mat"].sum(axis=1)
    order = sorted((a for a in inp["artists"] if n[inp["aidx"][a]] > 0), key=lambda a: (n[inp["aidx"][a]], a))
    decile_of = {a: min(10 * i // len(order), 9) for i, a in enumerate(order)}
    deciles: dict[int, list[int]] = defaultdict(list)
    for a, d in decile_of.items():
        deciles[d].append(a)
    total_pairs = sum(inp["pairs_per_artist"].values())
    print(f"artists {len(inp['artists']):,} (with train listeners {len(order):,}), users {inp['n_users']}, train pairs {total_pairs:,}")

    rows = []
    for t in THRESHOLDS:
        graph = build_graph(inp, t)
        covered = {e[0] for e in graph["edges"]}
        factors, lin, ctl, used = [], [], [], []
        for seed in range(args.repeats):
            f, l, c, m = measure(inp, graph, deciles, decile_of, args.sample, seed)
            factors.append(f), lin.append(l), ctl.append(c), used.append(m)
        rows.append({
            "min_tag_count": t, "edges": len(graph["edges"]), "tags": len(graph["members"]),
            "artist_coverage": len(covered) / len(inp["artists"]),
            "train_pair_coverage": sum(inp["pairs_per_artist"].get(a, 0) for a in covered) / total_pairs,
            "tags_per_artist": len(graph["edges"]) / len(inp["artists"]),
            "factor_mean": float(np.mean(factors)), "factor_std": float(np.std(factors, ddof=1)) if args.repeats > 1 else 0.0,
            "linked_dev": float(np.mean(lin)), "control_dev": float(np.mean(ctl)), "pairs_per_round": int(np.mean(used)),
        })
    # Old-style view: exclusive bins of A's count, with (top_tags = 5) and without (top_tags = 10 = Last.fm maximum) the per-artist cap.
    # The no-cap variant is the population of the old THRESHOLD.md 4.2 table (28,945 edges there).
    bins = {}
    for label, top_n in (("top5", KG_TOP_TAGS), ("nocap", 10)):
        graph1 = build_graph(inp, 1, top_n)
        bins[label] = []
        for lo, hi in [(1, 2), (3, 4), (5, 9), (10, 19), (20, 39), (40, 69), (70, 100)]:
            rs = [measure(inp, graph1, deciles, decile_of, args.sample, seed, lo, hi) for seed in range(args.repeats)]
            f = [r[0] for r in rs]
            bins[label].append({"count_bin": f"{lo}-{hi}", "edges": sum(lo <= e[2] <= hi for e in graph1["edges"]),
                                "factor_mean": float(np.mean(f)), "factor_std": float(np.std(f, ddof=1)) if args.repeats > 1 else 0.0})
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "tag_count_signal.json").write_text(json.dumps({"args": vars(args), "rows": rows, "bins": bins}, indent=1))
    print("\n| min_tag_count | edges | tags | artist cov | train-pair cov | tags/artist | linked dev | control dev | factor (b) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| >= {r['min_tag_count']} | {r['edges']:,} | {r['tags']} | {r['artist_coverage']:.1%} | {r['train_pair_coverage']:.1%} | "
              f"{r['tags_per_artist']:.2f} | {r['linked_dev']:.2f} | {r['control_dev']:.2f} | {r['factor_mean']:.2f} ± {r['factor_std']:.2f} |")
    for label, title in (("top5", "top_tags = 5 (as in the KG)"), ("nocap", "no per-artist cap (top_tags = 10, the old table's population)")):
        print(f"\nExclusive bins of A's count, min_tag_count = 1, {title}:\n| count of A | edges | factor (b) |\n|---|---|---|")
        for b in bins[label]:
            print(f"| {b['count_bin']} | {b['edges']:,} | {b['factor_mean']:.2f} ± {b['factor_std']:.2f} |")

if __name__ == "__main__":
    main()
