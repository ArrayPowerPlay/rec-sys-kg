"""Draw the figures used by the course report (sections "data" and "evaluation").

Two kinds of input:

* data figures are computed from the pipeline outputs (``data/interim/stage2_pairs.parquet``
  and ``data/processed/lastfm1k/lastfm1k.train.inter``);
* result figures use the numbers recorded in ``docs/results/EXPERIMENT_RESULTS.md``
  (warm table) and ``docs/results/EXPERIMENT_LOG.md`` sections 1 and 10.3 (learning
  curves, cold-user sweep) and ``experiments/cold_user_recent_pop.py`` (recent
  Pop on the cold-user fold). They are copied here as constants, so update them
  together with those documents.

Usage (repo root):
    uv run --with matplotlib python experiments/report_figures.py --out <report>/images
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
T1, T2 = 1223295225.6, 1233211739.2  # global split points (stage 3)


def vi(digits: int) -> FuncFormatter:
    """Tick formatter with a Vietnamese decimal comma."""
    return FuncFormatter(lambda x, _: f"{x:.{digits}f}".replace(".", ","))


def thousands(x: float, _=None) -> str:
    """Format an integer with '.' as thousands separator."""
    return f"{int(x):,}".replace(",", ".")


def save(fig, out: Path, name: str) -> None:
    """Write one figure as a vector PDF and close it."""
    fig.tight_layout()
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def timeline(out: Path) -> None:
    """Monthly first-listen (user, track) pairs, coloured by the split they fall in."""
    rows = duckdb.sql(
        f"""select date_trunc('month', make_timestamp(cast(first_ts * 1000000 as bigint))) m,
                   case when first_ts < {T1} then 0 when first_ts < {T2} then 1 else 2 end p,
                   count(*) n
            from 'data/interim/stage2_pairs.parquet' group by 1, 2 order by 1, 2"""
    ).fetchall()
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    bottom: dict = {}
    for part, (label, colour) in enumerate((("Train", BLUE), ("Valid", ORANGE), ("Test", AQUA))):
        sel = [(m, n) for m, p, n in rows if p == part]
        ax.bar([m for m, _ in sel], [n / 1000 for _, n in sel], width=25, color=colour, label=label,
               bottom=[bottom.get(m, 0) for m, _ in sel], edgecolor="white", linewidth=0.4)
        for m, n in sel:
            bottom[m] = bottom.get(m, 0) + n / 1000
    ax.set_ylabel("Cặp nghe lần đầu (nghìn)")
    ax.legend(frameon=False, ncol=3)
    save(fig, out, "data_timeline")


def long_tail(out: Path) -> None:
    """Histogram of the number of train users per catalog track."""
    counts = [r[0] for r in duckdb.sql(
        """select count(*) from read_csv('data/processed/lastfm1k/lastfm1k.train.inter',
               delim='\t', header=true) group by "item_id:token" """).fetchall()]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.hist(counts, bins=range(10, max(counts) + 6, 5), color=BLUE, edgecolor="white", linewidth=0.4)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.set_xlabel("Số người dùng đã nghe bài (trong train)")
    ax.set_ylabel("Số bài hát (thang log)")
    save(fig, out, "data_longtail")


def warm_results(out: Path) -> None:
    """Valid and test NDCG@10 of the four warm methods (error bars: sample std of 3 seeds)."""
    names = ["LightKG", "LightGCN", "Pop 20% cuối", "Pop toàn train"]
    panels = [("Valid", [0.0905, 0.0845, 0.0676, 0.0431], [0.0012, 0.0001, 0, 0]),
              ("Test", [0.0536, 0.0455, 0.0365, 0.0340], [0.0020, 0.0008, 0, 0])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, (title, values, std) in zip(axes, panels):
        ax.barh(names, values, xerr=std, color=[BLUE, GREY, GREY, GREY], height=0.65, capsize=3)
        for y, (v, s) in enumerate(zip(values, std)):
            ax.text(v + s + 0.002, y, f"{v:.4f}".replace(".", ","), va="center", fontsize=9)
        ax.set_title(f"{title} - NDCG@10", fontsize=10)
        ax.set_xlim(0, 0.115)
        ax.xaxis.set_major_formatter(vi(2))
    axes[0].invert_yaxis()
    save(fig, out, "result_warm")


def learning_curve(out: Path) -> None:
    """Valid NDCG@10 per epoch (3 seeds) and train BPR loss (seed 2022) of LightKG base."""
    seeds = {
        "2020": [807, 836, 893, 915, 878, 881, 816, 852, 892, 831, 820, 802, 769],
        "2021": [832, 860, 908, 859, 892, 825, 836, 831, 821, 818, 833, 797],
        "2022": [823, 836, 892, 887, 857, 833, 828, 835, 811, 795, 792, 771],
    }
    bpr = [0.568, 0.263, 0.183, 0.127, 0.099, 0.091, 0.089, 0.087, 0.087, 0.086, 0.085, 0.085]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for (seed, values), colour, marker in zip(seeds.items(), (BLUE, ORANGE, AQUA), "os^"):
        left.plot([v / 10000 for v in values], color=colour, marker=marker, ms=4, lw=1.6, label=f"seed {seed}")
    left.set_title("NDCG@10 trên valid", fontsize=10)
    left.set_xlabel("Epoch")
    left.yaxis.set_major_locator(MultipleLocator(0.005))
    left.yaxis.set_major_formatter(vi(3))
    left.legend(frameon=False, fontsize=8)
    right.plot(bpr, color=BLUE, marker="o", ms=4, lw=1.6)
    right.set_title("BPR loss trên train (seed 2022)", fontsize=10)
    right.set_xlabel("Epoch")
    right.yaxis.set_major_formatter(vi(1))
    save(fig, out, "result_curve")


def cold_user(out: Path) -> None:
    """Cold-user valid NDCG@10 against profile size K (train seed 2020, best L2 per K)."""
    k = [5, 10, 20]
    series = [("BPR fold-in (L2 tốt nhất)", [0.0727, 0.0723, 0.0826], BLUE, "o", "-"),
              ("Trung bình embedding", [0.0762, 0.0669, 0.0687], ORANGE, "s", "-"),
              ("Artist affinity", [0.0368, 0.0350, 0.0386], AQUA, "^", "-"),
              ("Pop 20% cuối (không dùng K)", [0.0728, 0.0728, 0.0728], "#333333", None, "--"),
              ("Pop toàn train (không dùng K)", [0.0450, 0.0450, 0.0450], GREY, None, ":")]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for label, values, colour, marker, style in series:
        ax.plot(k, values, color=colour, marker=marker, ls=style, lw=1.8, ms=6, label=label)
    ax.set_xticks(k)
    ax.set_ylim(0, 0.095)
    ax.set_xlim(4.5, 20.5)
    ax.set_xlabel("Số bài trong hồ sơ (K)")
    ax.set_ylabel("NDCG@10 trên valid")
    ax.yaxis.set_major_formatter(vi(2))
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, out, "result_colduser_k")


def main() -> None:
    """Parse the output folder and draw every figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
    for draw in (timeline, long_tail, warm_results, learning_curve, cold_user):
        draw(out)


if __name__ == "__main__":
    main()
