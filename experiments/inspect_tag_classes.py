#!/usr/bin/env python3
"""Inspect the tag-degree classes (``--common-degree-frac`` / ``--broad-degree-frac``) on the real data, locally.

What this script CAN and CANNOT tell you
----------------------------------------
It re-uses the signal factor of ``threshold_sweep.py`` (THRESHOLD.md section 3) to check the assumptions that
the written analysis could not check. It does NOT measure Recall/NDCG, so it cannot say which boundary is best
for the model; that is what docs/EXPERIMENTS.md (A2-A4) is for. Use it to decide whether the proxy is trustworthy
and which boundaries are worth putting into the model experiments.

Sections (``--sections``; default all)
--------------------------------------
bands      signal factor per tag-degree band (fractions of #artists), no cap, no classes. Is there a break anywhere?
strata     the same bands, split by the popularity of artist A (low / mid / high deciles). If the downward trend
           with degree disappears inside each stratum, the class differences were a popularity artefact.
tags       factor of every single tag whose degree fraction is >= ``--tag-min-frac`` (default 0.02): which tags
           pull a class up or down.
grid       candidate (common, broad) boundaries, per-class edges and factor, and the edge-weighted spread of the class
           factors ("between-class SD", with a Monte-Carlo uncertainty from the per-class std).
stability  needs ``reports/stage6_tag_degrees_<eval|full>.csv`` (written by ``scripts/06_build_kg.py``): for every
           candidate boundary, how many tags change class between the eval and the full KG, and which tags sit
           within ``--near`` (relative) of a boundary.

Run (needs the same inputs as threshold_sweep.py: data/interim parquet files and the crawl cache):
    uv run python experiments/inspect_tag_classes.py [--sections bands strata tags grid stability]
        [--sample 3000 --repeats 5]
Output: Markdown tables on stdout and experiments/results/inspect_tag_classes.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import threshold_sweep as ts  # noqa: E402
from common.config import (EVAL_NAME, FULL_NAME, KG_MAX_TAG_DEGREE_FRAC, KG_MIN_TAG_COUNT, KG_MIN_TAG_DEGREE,  # noqa: E402
                           KG_TOP_TAGS)

REPORTS = HERE.parent / "reports"
RESULTS = HERE / "results"

# Degree-fraction bands (lower inclusive, upper exclusive). The first band starts at the minimum tag degree.
BAND_EDGES = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 1.0]
# (common, broad); None = no such boundary. (None, None) = one class.
GRID = [(None, None), (0.01, None), (0.02, None), (0.005, None),
        (0.01, 0.05), (0.005, 0.03), (0.01, 0.03), (0.02, 0.05), (0.01, 0.07), (0.02, 0.07)]
DEFAULT = (0.01, 0.05)


def class_of(frac: float, common: float | None, broad: float | None) -> str:
    """Class of a tag with degree fraction ``frac`` (same rule as ``06_build_kg.py``)."""
    if common is None:
        return "all"
    if frac < common:
        return "specific"
    if broad is None or frac < broad:
        return "common"
    return "broad"


def between_sd(rows: list[tuple[float, float]]) -> float:
    """Edge-weighted standard deviation of the class factors; ``rows`` = [(edges, factor)]."""
    n = sum(e for e, _ in rows)
    mean = sum(e * f for e, f in rows) / n
    return (sum(e * (f - mean) ** 2 for e, f in rows) / n) ** 0.5


def between_sd_mc(rows: list[tuple[float, float, float]], draws: int = 2000) -> tuple[float, float]:
    """Monte-Carlo mean and std of the between-class SD when each class factor is ~ N(factor, std); rows = [(edges, f, std)]."""
    rng = np.random.default_rng(0)
    vals = [between_sd([(e, rng.normal(f, s)) for e, f, s in rows]) for _ in range(draws)]
    return float(np.mean(vals)), float(np.std(vals))


def full_graph(ctx, a):
    """All kept tags with no cap and no classes (so degree bands can be cut afterwards)."""
    return ts.build_tags(ctx, a.min_count, a.top, KG_MIN_TAG_DEGREE, 1.0, None, None)


# ----------------------------------------------------------------------------- sections
def section_bands(ctx, a) -> dict:
    """Signal factor per degree band."""
    g = full_graph(ctx, a)
    n = g["n_artists"]
    frac = {k: d / n for k, d in g["deg"].items()}
    print("\n### bands: signal factor per tag-degree band (no cap)\n| band (frac of artists) | tags | edges | factor (b) |\n|---|---|---|---|")
    out = []
    for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        flt = lambda e, lo=lo, hi=hi: lo <= frac[e[1]] < hi
        edges = [e for e in g["edges"] if flt(e)]
        if not edges:
            continue
        f, s, _ = ts.tag_factor(ctx, g, flt)
        row = {"lo": lo, "hi": hi, "tags": len({e[1] for e in edges}), "edges": len(edges), "factor": f, "std": s}
        out.append(row)
        print(f"| {lo:g} to < {hi:g} | {row['tags']} | {row['edges']:,} | {f:.2f} ± {s:.2f} |")
    steps = [(o1["factor"] / o2["factor"]) for o1, o2 in zip(out[:-1], out[1:])]
    if steps:
        print(f"\nRatio between consecutive bands: min {min(steps):.2f}, max {max(steps):.2f} "
              "(about constant = no natural break; a clear outlier = a candidate boundary).")
    return {"bands": out}


def section_strata(ctx, a) -> dict:
    """Signal factor per degree band, separately for low/mid/high popularity of artist A."""
    g = full_graph(ctx, a)
    n = g["n_artists"]
    frac = {k: d / n for k, d in g["deg"].items()}
    strata = {"low (deciles 0-2)": range(0, 3), "mid (3-6)": range(3, 7), "high (7-9)": range(7, 10)}
    bands = [(0.0, 0.01), (0.01, 0.05), (0.05, 0.10), (0.10, 1.0)]
    print("\n### strata: factor by tag-degree band and popularity of artist A\n| band | " + " | ".join(strata) + " |\n|---|" + "---|" * len(strata))
    out = []
    for lo, hi in bands:
        cells = []
        for sname, deciles in strata.items():
            pairs = [(e[0], e[1]) for e in g["edges"] if lo <= frac[e[1]] < hi and ctx.decile_of.get(e[0], -1) in deciles]
            if len(pairs) < 50:
                cells.append("n/a (<50 edges)")
                out.append({"band": [lo, hi], "stratum": sname, "edges": len(pairs)})
                continue
            f, s, _ = ctx.factor(pairs, lambda x, k: g["members"][k], lambda x, k: g["members"][k])
            cells.append(f"{f:.2f} ± {s:.2f} ({len(pairs):,})")
            out.append({"band": [lo, hi], "stratum": sname, "edges": len(pairs), "factor": f, "std": s})
        print(f"| {lo:g} to < {hi:g} | " + " | ".join(cells) + " |")
    print("\nRead down each column: if the factor still falls with degree inside every popularity stratum, the class "
          "differences are not a popularity artefact.")
    return {"strata": out}


def section_tags(ctx, a) -> dict:
    """Signal factor of every single tag with a large degree fraction."""
    g = full_graph(ctx, a)
    n = g["n_artists"]
    big = sorted((k for k, d in g["deg"].items() if d / n >= a.tag_min_frac and k in g["members"]), key=lambda k: -g["deg"][k])
    print(f"\n### tags: factor per tag with degree fraction >= {a.tag_min_frac:g}\n| tag | degree | frac | factor (b) |\n|---|---|---|---|")
    out = []
    for k in big:
        pairs = [(e[0], e[1]) for e in g["edges"] if e[1] == k]
        f, s, _ = ctx.factor(pairs, lambda x, kk: g["members"][kk], lambda x, kk: g["members"][kk])
        out.append({"tag": k, "degree": g["deg"][k], "frac": g["deg"][k] / n, "factor": f, "std": s})
        print(f"| {k} | {g['deg'][k]} | {g['deg'][k] / n:.3f} | {f:.2f} ± {s:.2f} |")
    return {"tags": out}


def section_grid(ctx, a) -> dict:
    """Per-class edges and factor for candidate boundaries, plus the between-class spread."""
    print(f"\n### grid: candidate boundaries (cap {a.cap:g})\n| common / broad | class | tags | edges | factor (b) | between-class SD (MC mean ± std) |\n|---|---|---|---|---|---|")
    out = []
    for common, broad in GRID:
        g = ts.build_tags(ctx, a.min_count, a.top, KG_MIN_TAG_DEGREE, a.cap, common, broad)
        rows, per = [], []
        for cls in sorted({e[2] for e in g["edges"]}):
            f, s, _ = ts.tag_factor(ctx, g, lambda e, cls=cls: e[2] == cls)
            ne = sum(e[2] == cls for e in g["edges"])
            nt = len({e[1] for e in g["edges"] if e[2] == cls})
            rows.append((ne, f, s))
            per.append({"class": cls, "tags": nt, "edges": ne, "factor": f, "std": s})
        sd, sd_std = between_sd_mc(rows) if len(rows) > 1 else (0.0, 0.0)
        label = f"{common} / {broad}" + (" (default)" if (common, broad) == DEFAULT else "")
        out.append({"common": common, "broad": broad, "classes": per, "between_sd": sd, "between_sd_std": sd_std})
        for i, p in enumerate(per):
            tail = f"{sd:.2f} ± {sd_std:.2f}" if i == 0 else ""
            print(f"| {label if i == 0 else ''} | {p['class']} | {p['tags']} | {p['edges']:,} | {p['factor']:.2f} ± {p['std']:.2f} | {tail} |")
    print("\nA difference of the between-class SD smaller than about twice its std cannot separate two boundary sets.")
    return {"grid": out}


def read_degrees(path: Path) -> dict[str, float]:
    """tag -> degree fraction from a ``stage6_tag_degrees_*.csv`` (artist family only)."""
    with open(path, newline="") as fh:
        return {r["tag"]: float(r["degree_frac"]) for r in csv.DictReader(fh) if r["family"] == "artist"}


def section_stability(ctx, a) -> dict:
    """Tags that change class between the eval and the full KG, per candidate boundary."""
    p_eval, p_full = REPORTS / f"stage6_tag_degrees_{EVAL_NAME}.csv", REPORTS / f"stage6_tag_degrees_{FULL_NAME}.csv"
    if not (p_eval.exists() and p_full.exists()):
        print(f"\n### stability: skipped; run scripts/06_build_kg.py first ({p_eval.name}, {p_full.name} not found)")
        return {"stability": "skipped"}
    fe, ff = read_degrees(p_eval), read_degrees(p_full)
    both = sorted(set(fe) & set(ff))
    print(f"\n### stability: eval vs full ({len(both)} tags in both; cap {a.cap:g})\n| common / broad | tags that change class | of which cross the cap | tags within {a.near:.0%} of a boundary |\n|---|---|---|---|")
    out = []
    for common, broad in GRID:
        if common is None:
            continue
        bounds = [b for b in (common, broad, a.cap) if b]

        def cls(f):
            return "dropped" if f > a.cap else class_of(f, common, broad)

        changed = [t for t in both if cls(fe[t]) != cls(ff[t])]
        cross_cap = [t for t in changed if "dropped" in (cls(fe[t]), cls(ff[t]))]
        near = [t for t in both if any(abs(f - b) / b <= a.near for f in (fe[t], ff[t]) for b in bounds)]
        label = f"{common} / {broad}" + (" (default)" if (common, broad) == DEFAULT else "")
        out.append({"common": common, "broad": broad, "changed": changed, "near": near})
        shown = ", ".join(near[:6]) + (" ..." if len(near) > 6 else "")
        print(f"| {label} | {len(changed)} ({', '.join(changed[:6])}{' ...' if len(changed) > 6 else ''}) | {len(cross_cap)} | {len(near)}: {shown} |")
    return {"stability": out}


SECTIONS = {"bands": section_bands, "strata": section_strata, "tags": section_tags, "grid": section_grid, "stability": section_stability}


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the requested sections."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sections", nargs="+", choices=list(SECTIONS), default=list(SECTIONS))
    ap.add_argument("--sample", type=int, default=3000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--min-count", type=int, default=KG_MIN_TAG_COUNT)
    ap.add_argument("--top", type=int, default=KG_TOP_TAGS)
    ap.add_argument("--cap", type=float, default=KG_MAX_TAG_DEGREE_FRAC)
    ap.add_argument("--tag-min-frac", type=float, default=0.02)
    ap.add_argument("--near", type=float, default=0.15, help="relative distance to a boundary that counts as 'near'")
    a = ap.parse_args(argv)
    ctx = ts.Ctx(a.sample, a.repeats)
    print(f"artists {len(ctx.inp['artists']):,}, users {ctx.inp['n_users']}, train pairs {ctx.total_pairs:,}; "
          f"min_count={a.min_count} top={a.top} min_deg={KG_MIN_TAG_DEGREE} cap={a.cap:g}")
    res: dict = {"args": vars(a)}
    for name in a.sections:
        res.update(SECTIONS[name](ctx, a))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "inspect_tag_classes.json").write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
