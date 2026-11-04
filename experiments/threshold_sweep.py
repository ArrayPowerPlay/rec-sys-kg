#!/usr/bin/env python3
"""Experiment: sequential re-measurement of the KG thresholds (THRESHOLD.md), one stage per parameter group.

Purpose
-------
Re-measures every stage-6 threshold with ONE consistent method (the "signal factor, method (b)" of E1/E2), so
that all numbers in THRESHOLD.md are comparable. Parameters are fixed one at a time: each stage sweeps one
parameter while the others stay at the values already fixed (the ``--min-count/--top/--min-deg/--max-frac/
--common/--broad`` flags carry the fixed values from earlier stages).

Defaults are the NEUTRAL ("filter off") value of every parameter, so a stage only sees the parameters fixed
before it: pass the already fixed values explicitly (``--min-count 5 --max-frac 0.10 ...``).
Neutral values: min-count 0, top 10 (= Last.fm maximum), min-deg 1, max-frac 1.0, sim-k 50, sim-min-match 0.0.

Stages (``--stage``)
--------------------
count    sweep ``--min-tag-count`` (cumulative)
cap      sweep ``--max-degree-frac`` (cumulative) + signal factor by tag-degree bin (no cap, exclusive bins)
top      sweep ``--top-tags`` (cumulative, "keep top N")
mindeg   sweep ``--min-tag-degree`` (cumulative)
classes  compare ways of splitting surviving tags into relation classes (common/broad boundaries), per-class factor
simk     ``--similar-top-k`` sweep + factor by candidate rank
simmm    ``--similar-min-match`` sweep + factor by match bin (needs ``--sim-k``)
simin    ``--similar-max-in-frac`` sweep (needs ``--sim-k`` and ``--sim-min-match``)

Signal factor, method (b) (TRAIN split of the eval variant only -> no leakage)
-----------------------------------------------------------------------------
Linked pair (A, B): two artists sharing a kept tag g (tag stages) or an edge A -> B (similar stage).
Deviation of a pair = (#train users hearing both) / (n_A * n_B / N). Control pair = (A, B') where B' is in the
same popularity decile as B (10 quantile groups of n over KG artists), B' != A and B' is NOT linked to A (does
not carry g / is not a valid similar candidate of A). Factor = mean(dev of linked) / mean(dev of control) over
``--sample`` sampled pairs, repeated for ``--repeats`` seeds (mean and sample std).
Coverage: artist coverage = artists with >= 1 edge of the relation; train-pair coverage = share of train
(user, track) pairs whose artist has >= 1 edge.

Run:  uv run python experiments/threshold_sweep.py --stage cap [--sample 3000 --repeats 5]
Output: experiments/results/threshold_sweep_<stage>.json (+ Markdown tables on stdout).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from tag_count_signal import load_inputs, select_tags  # noqa: E402
from common.config import CRAWL_CACHE, INTERIM  # noqa: E402
from common.text_norm import normalize_artist  # noqa: E402

RESULTS = HERE / "results"


# ----------------------------------------------------------------------------- shared measurement helpers
class Ctx:
    """Holds the loaded inputs plus popularity deciles so every stage measures the same way."""

    def __init__(self, sample: int, repeats: int):
        self.inp = load_inputs()
        self.sample, self.repeats = sample, repeats
        inp = self.inp
        self.n = inp["mat"].sum(axis=1)
        order = sorted((a for a in inp["artists"] if self.n[inp["aidx"][a]] > 0), key=lambda a: (self.n[inp["aidx"][a]], a))
        self.usable = set(order)
        self.decile_of = {a: min(10 * i // len(order), 9) for i, a in enumerate(order)}
        self.deciles: dict[int, list[int]] = defaultdict(list)
        for a, d in self.decile_of.items():
            self.deciles[d].append(a)
        self.total_pairs = sum(inp["pairs_per_artist"].values())

    def deviations(self, a_ids: list[int], b_ids: list[int]) -> np.ndarray:
        """Co-listen deviation of many (A, B) pairs: shared train users / (n_A * n_B / N)."""
        aidx, mat = self.inp["aidx"], self.inp["mat"]
        ai = np.array([aidx[a] for a in a_ids])
        bi = np.array([aidx[b] for b in b_ids])
        co = (mat[ai] & mat[bi]).sum(axis=1)
        return co / (self.n[ai] * self.n[bi] / self.inp["n_users"])

    def factor(self, pairs: list[tuple], partners, banned) -> tuple[float, float, int]:
        """Signal factor (mean, std over seeds, #pairs per round).

        ``pairs`` are items (a, key); ``partners(a, key)`` returns the candidate B list for the linked pair
        (or the single B for fixed pairs); ``banned(a, key)`` returns the set B' must avoid.
        """
        vals, used = [], []
        usable = [p for p in pairs if p[0] in self.usable]
        for seed in range(self.repeats):
            rng = random.Random(seed)
            items = usable[:]
            rng.shuffle(items)
            A, B, C = [], [], []
            for a, key in items:
                if len(A) >= self.sample:
                    break
                others = [m for m in partners(a, key) if m != a and m in self.usable]
                if not others:
                    continue
                b = rng.choice(others)
                ban = banned(a, key)
                pool = self.deciles[self.decile_of[b]]
                for _ in range(100):
                    c = rng.choice(pool)
                    if c != a and c not in ban:
                        break
                else:
                    continue
                A.append(a), B.append(b), C.append(c)
            if not A:
                return float("nan"), float("nan"), 0
            vals.append(self.deviations(A, B).mean() / self.deviations(A, C).mean())
            used.append(len(A))
        return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0), int(np.mean(used))


def build_tags(ctx: Ctx, min_count: int, top_n: int, min_deg: int, max_frac: float, common: float | None, broad: float | None) -> dict:
    """Rebuild the artist-tag part of the eval KG like ``06_build_kg.py``; return edges (a, g, class), degrees and members.

    Class is "specific" (frac < common), "common" (common <= frac < broad), "broad" (broad <= frac <= max_frac);
    ``common=None`` means a single class "all"; ``broad=None`` means no broad class (two classes).
    """
    artists = ctx.inp["artists"]
    per = {a: select_tags(ctx.inp["tags"].get(a, []), min_count, top_n) for a in artists}
    deg = Counter(k for t in per.values() for k, _ in t)
    keep = {}
    for k, d in deg.items():
        frac = d / len(artists)
        if d < min_deg or frac > max_frac:
            continue
        if common is None:
            keep[k] = "all"
        elif frac < common:
            keep[k] = "specific"
        elif broad is None or frac < broad:
            keep[k] = "common"
        else:
            keep[k] = "broad"
    members: dict[str, set[int]] = defaultdict(set)
    edges = []
    for a, tags in per.items():
        for k, _ in tags:
            if k in keep:
                members[k].add(a)
                edges.append((a, k, keep[k]))
    return {"edges": edges, "deg": deg, "members": members, "n_artists": len(artists)}


def tag_factor(ctx: Ctx, g: dict, edge_filter=lambda e: True) -> tuple[float, float, int]:
    """Signal factor of the tag edges of graph ``g`` that pass ``edge_filter``."""
    pairs = [(a, k) for a, k, c in g["edges"] if edge_filter((a, k, c))]
    return ctx.factor(pairs, lambda a, k: g["members"][k], lambda a, k: g["members"][k])


def tag_row(ctx: Ctx, g: dict) -> dict:
    """One summary row for a tag graph: size, coverage and signal factor."""
    covered = {e[0] for e in g["edges"]}
    f, s, m = tag_factor(ctx, g)
    return {"edges": len(g["edges"]), "tags": len(g["members"]), "artist_cov": len(covered) / g["n_artists"],
            "pair_cov": sum(ctx.inp["pairs_per_artist"].get(a, 0) for a in covered) / ctx.total_pairs,
            "tags_per_artist": len(g["edges"]) / g["n_artists"], "factor": f, "std": s, "pairs": m}


def fmt(r: dict) -> str:
    """Markdown cells shared by the sweep tables."""
    return (f"{r['edges']:,} | {r['tags']} | {r['artist_cov']:.1%} | {r['pair_cov']:.1%} | {r['tags_per_artist']:.2f} | "
            f"{r['factor']:.2f} ± {r['std']:.2f}")


HEAD = "edges | tags | artist cov | train-pair cov | tags/artist | factor (b) |\n|---|---|---|---|---|---|---|"


# ----------------------------------------------------------------------------- stages
def stage_count(ctx: Ctx, a) -> dict:
    """Sweep min_tag_count (cumulative: keep every tag with count >= t)."""
    out = []
    print("\n### min_tag_count sweep\n| min_count | " + HEAD)
    for t in (0, 1, 3, 5, 10, 15, 20, 30, 40, 70):
        r = tag_row(ctx, build_tags(ctx, t, a.top, a.min_deg, a.max_frac, None, None))
        out.append({"min_count": t, **r})
        print(f"| {t} | {fmt(r)} |")
    return {"sweep": out}


def stage_cap(ctx: Ctx, a) -> dict:
    """Sweep max_degree_frac (cumulative) and measure the factor by tag-degree bin on the uncapped graph."""
    out = {"sweep": [], "bins": []}
    print("\n### max_degree_frac sweep\n| cap | " + HEAD)
    for cap in (0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 1.0):
        g = build_tags(ctx, a.min_count, a.top, a.min_deg, cap, None, None)
        r = tag_row(ctx, g)
        out["sweep"].append({"cap": cap, **r})
        print(f"| {cap} | {fmt(r)} |")
    g = build_tags(ctx, a.min_count, a.top, a.min_deg, 1.0, None, None)
    n = g["n_artists"]
    print(f"\n### factor by tag degree (no cap, exclusive bins; {n} artists)\n| degree | frac | tags | edges | factor (b) |\n|---|---|---|---|---|")
    for lo, hi in [(2, 2), (3, 4), (5, 9), (10, 24), (25, 49), (50, 99), (100, 249), (250, int(0.10 * n)), (int(0.10 * n) + 1, n)]:
        sel = {k for k, d in g["deg"].items() if lo <= d <= hi and k in g["members"]}
        f, s, _ = tag_factor(ctx, g, lambda e: e[1] in sel)
        ne = sum(e[1] in sel for e in g["edges"])
        out["bins"].append({"lo": lo, "hi": hi, "tags": len(sel), "edges": ne, "factor": f, "std": s})
        print(f"| {lo}-{hi} | {lo / n:.2%}-{hi / n:.2%} | {len(sel)} | {ne:,} | {f:.2f} ± {s:.2f} |")
    # a few named popular tags, cumulative class "above the cap"
    for k in ("rock", "indie", "electronic", "alternative", "female vocalists", "pop", "indie rock"):
        key = k.replace(" ", "")
        if key in g["members"]:
            f, s, _ = tag_factor(ctx, g, lambda e: e[1] == key)
            print(f"  tag {k}: degree {g['deg'][key]} ({g['deg'][key] / n:.1%}), factor {f:.2f} ± {s:.2f}")
    return out


def stage_top(ctx: Ctx, a) -> dict:
    """Sweep top_tags (cumulative)."""
    out = []
    print("\n### top_tags sweep\n| top_tags | " + HEAD)
    for top in (1, 2, 3, 4, 5, 6, 8, 10):
        r = tag_row(ctx, build_tags(ctx, a.min_count, top, a.min_deg, a.max_frac, None, None))
        out.append({"top": top, **r})
        print(f"| {top} | {fmt(r)} |")
    return {"sweep": out}


def stage_mindeg(ctx: Ctx, a) -> dict:
    """Sweep min_tag_degree (cumulative)."""
    out = []
    print("\n### min_tag_degree sweep\n| min_deg | " + HEAD)
    for md in (1, 2, 3, 5, 10):
        r = tag_row(ctx, build_tags(ctx, a.min_count, a.top, md, a.max_frac, None, None))
        out.append({"min_deg": md, **r})
        print(f"| {md} | {fmt(r)} |")
    return {"sweep": out}


def stage_classes(ctx: Ctx, a) -> dict:
    """Compare class boundaries; report edges / tags / factor of every class."""
    out = []
    print("\n### relation-class boundaries\n| common | broad | class | tags | edges | factor (b) |\n|---|---|---|---|---|---|")
    configs = [(None, None), (0.005, None), (0.01, None), (0.02, None), (0.05, None),
               (0.01, 0.05), (0.02, 0.05), (0.01, 0.03), (0.01, 0.07), (0.005, 0.03), (0.02, 0.07)]
    for common, broad in configs:
        g = build_tags(ctx, a.min_count, a.top, a.min_deg, a.max_frac, common, broad)
        for cls in sorted({e[2] for e in g["edges"]}):
            f, s, _ = tag_factor(ctx, g, lambda e: e[2] == cls)
            ne = sum(e[2] == cls for e in g["edges"])
            nt = len({e[1] for e in g["edges"] if e[2] == cls})
            out.append({"common": common, "broad": broad, "class": cls, "tags": nt, "edges": ne, "factor": f, "std": s})
            print(f"| {common} | {broad} | {cls} | {nt} | {ne:,} | {f:.2f} ± {s:.2f} |")
    return {"classes": out}


def load_similar(ctx: Ctx) -> dict[int, list[tuple[float, int]]]:
    """Valid similar candidates per artist (both ends in the eval KG, A != B) as (match, B), best first."""
    import sqlite3
    con = duckdb.connect()
    rows = con.execute(f"SELECT artist_id, artist_mbid, name_norm, n_scrobbles FROM read_parquet('{INTERIM / 'stage1_artists.parquet'}')").fetchall()
    by_mbid = {m: i for i, m, _, _ in rows if m}
    best: dict[str, tuple[int, int]] = {}
    for i, _, nn, ns in rows:
        if nn not in best or ns > best[nn][0]:
            best[nn] = (ns, i)
    by_name = {k: v[1] for k, v in best.items()}
    in_kg = set(ctx.inp["artists"])
    sim: dict[int, list] = {}
    for key, payload in sqlite3.connect(CRAWL_CACHE).execute("SELECT key, payload FROM cache WHERE kind='artist_similar'"):
        a = int(key)
        if a not in in_kg:
            continue
        lst = {}
        for sname, smbid, match in json.loads(payload):
            b = by_mbid.get(smbid) if smbid else None
            b = b if b is not None else by_name.get(normalize_artist(sname))
            if b is not None and b != a and b in in_kg:
                lst[b] = max(lst.get(b, 0), match)
        sim[a] = sorted(((m, b) for b, m in lst.items()), key=lambda x: (-x[0], x[1]))
    return sim


def sim_edges(sim: dict, k: int, min_match: float, max_in_frac: float, n_art: int) -> list[tuple[int, int]]:
    """Apply min-match, top-k and in-degree cap exactly like ``06_build_kg.py``."""
    picked = [(a, b) for a, lst in sim.items() for m, b in [x for x in lst if x[0] >= min_match][:k]]
    indeg = Counter(b for _, b in picked)
    return [(a, b) for a, b in picked if indeg[b] <= max_in_frac * n_art]


def sim_factor(ctx: Ctx, sim: dict, pairs: list[tuple[int, int]]) -> tuple[float, float, int]:
    """Signal factor of similar_to pairs; control avoids every valid similar candidate of A."""
    cand = {a: {b for _, b in lst} for a, lst in sim.items()}
    f = ctx.factor([(a, b) for a, b in pairs], lambda a, b: [b], lambda a, b: cand[a])
    return f


def _sim_setup(ctx: Ctx):
    """Return (valid similar candidates, #artists)."""
    return load_similar(ctx), len(ctx.inp["artists"])


def _cov(ctx: Ctx, e: list, n_art: int) -> tuple[float, float]:
    """Artist coverage and train-pair coverage of a list of similar_to edges."""
    cov = {x for x, _ in e} | {y for _, y in e}
    return len(cov) / n_art, sum(ctx.inp["pairs_per_artist"].get(x, 0) for x in cov) / ctx.total_pairs


def stage_simk(ctx: Ctx, a) -> dict:
    """similar_to: factor by candidate rank (exclusive) and top-k sweep (cumulative); min_match fixed by ``--sim-min-match``."""
    sim, n_art = _sim_setup(ctx)
    out: dict = {"rank": [], "topk": []}
    print("\n### factor by candidate rank (valid candidates, match >= min_match, exclusive)\n| rank | pairs | factor (b) |\n|---|---|---|")
    for lo, hi in [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 50)]:
        pairs = [(x, b) for x, lst in sim.items() for m, b in [y for y in lst if y[0] >= a.sim_min_match][lo - 1:hi]]
        f, s_, _ = sim_factor(ctx, sim, pairs)
        out["rank"].append({"rank": f"{lo}-{hi}", "pairs": len(pairs), "factor": f, "std": s_})
        print(f"| {lo}-{hi} | {len(pairs):,} | {f:.2f} ± {s_:.2f} |")
    print("\n### top-k sweep (cumulative)\n| k | edges | artist cov | train-pair cov | max in-degree | factor (b) |\n|---|---|---|---|---|---|")
    for k in (1, 3, 5, 10, 20, 50):
        e = sim_edges(sim, k, a.sim_min_match, 1.0, n_art)
        ac, pc = _cov(ctx, e, n_art)
        f, s_, _ = sim_factor(ctx, sim, e)
        mx = max(Counter(b for _, b in e).values())
        out["topk"].append({"k": k, "edges": len(e), "artist_cov": ac, "pair_cov": pc, "max_indeg": mx, "factor": f, "std": s_})
        print(f"| {k} | {len(e):,} | {ac:.1%} | {pc:.1%} | {mx} | {f:.2f} ± {s_:.2f} |")
    return out


def stage_simmm(ctx: Ctx, a) -> dict:
    """similar_to: factor by match bin (exclusive) and min-match sweep (cumulative) for the fixed ``--sim-k``."""
    sim, n_art = _sim_setup(ctx)
    out: dict = {"match_bins": [], "minmatch": []}
    print("\n### factor by match (exclusive bins, all valid candidates)\n| match | pairs | factor (b) |\n|---|---|---|")
    for lo, hi in [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 0.75), (0.75, 1.01)]:
        pairs = [(x, b) for x, lst in sim.items() for m, b in lst if lo <= m < hi]
        f, s_, _ = sim_factor(ctx, sim, pairs)
        out["match_bins"].append({"bin": f"{lo}-{hi}", "pairs": len(pairs), "factor": f, "std": s_})
        print(f"| {lo}-{hi} | {len(pairs):,} | {f:.2f} ± {s_:.2f} |")
    print(f"\n### min-match sweep (cumulative, k = {a.sim_k})\n| min_match | edges | artist cov | train-pair cov | factor (b) |\n|---|---|---|---|---|")
    for mm in (0.0, 0.1, 0.2, 0.3, 0.5):
        e = sim_edges(sim, a.sim_k, mm, 1.0, n_art)
        ac, pc = _cov(ctx, e, n_art)
        f, s_, _ = sim_factor(ctx, sim, e)
        out["minmatch"].append({"min_match": mm, "edges": len(e), "artist_cov": ac, "pair_cov": pc, "factor": f, "std": s_})
        print(f"| {mm} | {len(e):,} | {ac:.1%} | {pc:.1%} | {f:.2f} ± {s_:.2f} |")
    return out


def stage_simin(ctx: Ctx, a) -> dict:
    """similar_to: in-degree cap sweep for the fixed ``--sim-k`` and ``--sim-min-match``."""
    sim, n_art = _sim_setup(ctx)
    base = sim_edges(sim, a.sim_k, a.sim_min_match, 1.0, n_art)
    indeg = Counter(b for _, b in base)
    out: dict = {"indeg": [], "max_indeg": max(indeg.values()), "p99": float(np.percentile(list(indeg.values()), 99))}
    print(f"\n### in-degree cap sweep (k = {a.sim_k}, min_match = {a.sim_min_match}); {len(base):,} edges\n| cap (x #artists) | edges kept | edges blocked | nodes blocked |\n|---|---|---|---|")
    for cap in (0.10, 0.05, 0.03, 0.02, 0.01, 0.005):
        blocked = [b for b, d in indeg.items() if d > cap * n_art]
        be = sum(indeg[b] for b in blocked)
        out["indeg"].append({"cap": cap, "edges_blocked": be, "nodes_blocked": len(blocked)})
        print(f"| {cap} (= {cap * n_art:.0f}) | {len(base) - be:,} | {be} | {len(blocked)} |")
    print(f"max in-degree {max(indeg.values())} ({max(indeg.values()) / n_art:.2%}); p99 {out['p99']:.0f}")
    return out


def main() -> None:
    """Parse arguments, run the requested stage, save the JSON."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=["count", "cap", "top", "mindeg", "classes", "simk", "simmm", "simin"])
    ap.add_argument("--sample", type=int, default=3000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--min-count", type=int, default=0)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-deg", type=int, default=1)
    ap.add_argument("--max-frac", type=float, default=1.0)
    ap.add_argument("--sim-k", type=int, default=50)
    ap.add_argument("--sim-min-match", type=float, default=0.0)
    a = ap.parse_args()
    ctx = Ctx(a.sample, a.repeats)
    print(f"stage {a.stage}; fixed: min_count={a.min_count} top={a.top} min_deg={a.min_deg} max_frac={a.max_frac}; "
          f"artists {len(ctx.inp['artists']):,}, users {ctx.inp['n_users']}, train pairs {ctx.total_pairs:,}")
    res = {"count": stage_count, "cap": stage_cap, "top": stage_top, "mindeg": stage_mindeg, "classes": stage_classes, "simk": stage_simk, "simmm": stage_simmm, "simin": stage_simin}[a.stage](ctx, a)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"threshold_sweep_{a.stage}.json").write_text(json.dumps({"args": vars(a), **res}, indent=1))


if __name__ == "__main__":
    main()
