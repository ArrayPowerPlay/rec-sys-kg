"""Print the result tables of docs/EXPERIMENT_RESULTS.md (markdown) from the files of finished runs.

Why a script: mean +- std and the paired differences to base are computed the same way every time
(sample std, i.e. divide by n-1), instead of by hand.

Sources (no GPU needed, plain Python 3):
  * runs/**/result.json                  every run made after result.json was introduced
  * train_base_s{2020,2021,2022}.log     the three base runs (made before result.json existed;
                                         the log lines "Best validation metrics" / "Test metrics")
  * experiments/results/pop_baselines.json   Pop counted correctly (script, no seed)

Usage (repo root):
    python scripts/server/results_tables.py
"""
from __future__ import annotations

import ast
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (2020, 2021, 2022)
METRICS = ["recall@10", "recall@20", "ndcg@10", "ndcg@20", "mrr@10", "mrr@20"]
# paired t-test, two-sided 5 %, df = 2 (3 seeds)
T_CRIT_DF2 = 4.30
NOISE_SD = 0.0012  # sd of valid NDCG@10 between seeds of base (docs section 1)
THRESHOLD = 0.003


def read_result(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def base_from_log(seed: int) -> dict | None:
    """valid/test metrics of base_s<seed> from its training log."""
    log = ROOT / f"train_base_s{seed}.log"
    if not log.exists():
        return None
    text = log.read_text(encoding="utf-8", errors="replace")
    out = {}
    for key, label in (("valid", "Best validation metrics"), ("test", "Test metrics")):
        m = re.search(label + r": OrderedDict\((\[.*?\])\)", text)
        out[key] = dict(ast.literal_eval(m.group(1))) if m else None
    best = re.search(r"best eval result in epoch (\d+)", text)
    out["best_epoch"] = int(best.group(1)) if best else None
    out["epochs_run"] = len(re.findall(r"epoch \d+ evaluating", text))
    return out


def runs_of(prefix: str, folder: str = "lightkg/gpu") -> list[dict]:
    """[{valid, test, best_epoch, epochs_run}] for seeds 2020..2022 (missing seeds skipped)."""
    rows = []
    for seed in SEEDS:
        if prefix == "base":
            b = base_from_log(seed)
            if b:
                rows.append({"seed": seed, "valid": b["valid"], "test": b["test"],
                             "best_epoch": b["best_epoch"], "epochs_run": b["epochs_run"]})
            continue
        r = read_result(ROOT / "runs" / folder / f"{prefix}_s{seed}" / "result.json")
        if r is not None:
            rows.append({"seed": seed, "valid": r["best_valid"], "test": r.get("test"),
                         "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"]})
    return rows


def fmt(values: list[float]) -> str:
    """mean +- sample std for >= 2 values, the plain value for 1."""
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.4f}".replace(".", ",")
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}".replace(".", ",")


def table(rows_def: list[tuple[str, str, str]], split: str) -> str:
    head = "| Mô hình / run | Số seed | " + " | ".join(m.replace("@", "@") for m in METRICS) + " |"
    lines = [head, "|---|---|" + "---|" * len(METRICS)]
    for label, prefix, folder in rows_def:
        rows = runs_of(prefix, folder)
        rows = [r for r in rows if r.get(split)]
        if not rows:
            continue
        cells = [fmt([r[split][m] for r in rows]) for m in METRICS]
        lines.append(f"| {label} | {len(rows)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired(prefix: str) -> str:
    """Paired valid NDCG@10 difference of a variant to base, per seed + mean + t statistic."""
    base = {r["seed"]: r["valid"]["ndcg@10"] for r in runs_of("base")}
    var = {r["seed"]: r["valid"]["ndcg@10"] for r in runs_of(prefix)}
    seeds = [s for s in SEEDS if s in base and s in var]
    diffs = [var[s] - base[s] for s in seeds]
    if len(diffs) < 3:
        return f"{prefix}: only {len(diffs)} seeds"
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    t = mean / (sd / len(diffs) ** 0.5) if sd > 0 else float("inf")
    if mean >= THRESHOLD and abs(t) >= T_CRIT_DF2:
        verdict = "hơn base"
    elif mean <= -THRESHOLD and abs(t) >= T_CRIT_DF2:
        verdict = "kém base"
    else:
        verdict = "chưa phân biệt được"
    per = " / ".join(f"{d:+.4f}".replace(".", ",") for d in diffs)
    return (f"| `{prefix}` | {per} | {mean:+.4f} | {sd:.4f} | {t:+.2f} | {verdict} |").replace(".", ",")


def cold_table(split: str) -> str:
    """Cold-item table (D33): LightKG base (3 seeds, mean +- sample std) and the three baselines."""
    files = [ROOT / "runs/lightkg/gpu" / f"base_s{seed}" / "cold_result.json" for seed in SEEDS]
    cold = [json.loads(f.read_text())["cold"][split] for f in files if f.exists()]
    if not cold:
        return "no cold_result.json"
    lines = ["| Phương pháp | Số seed | " + " | ".join(METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for label, key in (("Ngẫu nhiên", "random"), ("Độ phổ biến nghệ sĩ", "artist_popularity"),
                       ("Bài của nghệ sĩ user hay nghe", "user_artist_affinity")):
        lines.append(f"| {label} | không seed | " + " | ".join(
            f"{cold[0][key][m]:.4f}".replace(".", ",") for m in METRICS) + " |")
    lines.append(f"| **LightKG base** | {len(cold)} | " + " | ".join(
        fmt([c["lightkg"][m] for c in cold]) for m in METRICS) + " |")
    return "\n".join(lines)


def main() -> None:
    main_rows = [
        ("LightKG base", "base", "lightkg/gpu"),
        ("`kg_artist_only` (KG chỉ có nghệ sĩ)", "kg_artist_only", "lightkg/gpu"),
        ("`kg_no_tag` (bỏ tag)", "kg_no_tag", "lightkg/gpu"),
        ("`kg_no_similar` (bỏ nghệ sĩ giống nhau)", "kg_no_similar", "lightkg/gpu"),
        ("`layer3` (3 lớp lan truyền)", "layer3", "lightkg/gpu"),
        ("`item_loss=1e-6`", "tune_il1e-6", "lightkg/gpu"),
        ("`learning_rate=1e-4` (1 seed)", "tune_lr1e-4", "lightkg/gpu"),
        ("`mess_dropout_rate=0.3` (1 seed)", "tune_mdrop0.3", "lightkg/gpu"),
        ("LightGCN", "lightgcn", "lightgcn"),
        ("Pop RecBole (đếm thiếu)", "pop", "pop"),
    ]
    print("## VALID (checkpoint tốt nhất theo NDCG@10 valid)\n")
    print(table(main_rows, "valid"))
    print("\n## TEST (chỉ run đã chấm test)\n")
    print(table(main_rows, "test"))
    pop = json.loads((ROOT / "experiments/results/pop_baselines.json").read_text())["variants"]
    for name, key in (("Pop toàn train (đếm đúng)", "pop_all_train"), ("Pop 20% cuối", "pop_last_20pct_inter")):
        for split in ("valid", "test"):
            v = pop[key][split]
            print(f"\n{name} {split}: " + " | ".join(f"{m} {v[m]}" for m in METRICS))
    for split in ("valid", "test"):
        print(f"\n## COLD {split} (bài cold, D33)\n")
        print(cold_table(split))
    print("\n## Hiệu theo cặp seed (valid NDCG@10, biến thể − base)\n")
    print("| Biến thể | Hiệu từng seed 2020/2021/2022 | Trung bình | Std mẫu | t | Kết luận |")
    print("|---|---|---|---|---|---|")
    for prefix in ("kg_artist_only", "kg_no_tag", "kg_no_similar", "layer3", "tune_il1e-6"):
        print(paired(prefix))
    print("\n## Epoch tốt nhất / số epoch đã chạy\n")
    for label, prefix, folder in main_rows:
        rows = runs_of(prefix, folder)
        print(label, [(r.get("best_epoch"), r.get("epochs_run")) for r in rows])


if __name__ == "__main__":
    main()
