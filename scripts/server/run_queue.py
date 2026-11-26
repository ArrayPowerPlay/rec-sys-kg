#!/usr/bin/env python
"""run_queue.py - keep GPUs busy with a small, pre-approved set of LightKG ablation runs.

Approved by the project owner (2026-11-25, final):
  * four ablation variants x seeds 2020/2021/2022 (A: KG with performed_by only, B: no tag
    relations, C: no similar_to, D: layer=3), stopping_step as in base (12 runs);
  * one deployment run on lastfm1k_full with the base config for exactly 3 epochs
    (D24/D35), started on the first GPU that becomes idle after the seed-2020 runs.
  * A GPU that becomes idle is given the next job immediately.
Nothing else is run. This script polls every minute, so it can be started while the seed-2020
runs are already running (it recognises them by `--run-name` in the process list). It exits when
nothing is left to run or running. A run that dies without result.json is retried once.

Usage (repo root, env active, WANDB_API_KEY exported):
    nohup python scripts/server/run_queue.py > runs/logs/scheduler.log 2>&1 &
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GPUS = [0, 1, 2, 3]
MIN_FREE_MB = 25000
MAX_USED_MB = 3000  # GPU counts as idle only if almost empty
BASE_SEED2020_VALID = 0.0915  # base_s2020 (docs/EXPERIMENT_LOG.md section 1)
EFFECT_MIN = 0.002
POLL_S = 60
START_GUARD_S = 600  # a new run needs minutes before it shows up in GPU memory
BASE_ARGS = ["--implementation", "gpu", "--max-epochs", "50"]
ABL = ROOT / "data" / "ablation"
VARIANTS = {
    "kg_artist_only": ["--data-dir", str(ABL / "kg_artist_only" / "lastfm1k")],
    "kg_no_tag": ["--data-dir", str(ABL / "kg_no_tag" / "lastfm1k")],
    "kg_no_similar": ["--data-dir", str(ABL / "kg_no_similar" / "lastfm1k")],
    "layer3": ["--set", "layer=3"],
}

launched_at: dict[int, float] = {}
children: dict[str, tuple[subprocess.Popen, int]] = {}
attempts: dict[str, int] = {}
failed: set[str] = set()


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def result(name: str):
    p = ROOT / "runs" / "lightkg" / "gpu" / name / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


def running_names() -> set[str]:
    out = subprocess.run(["ps", "-ww", "-eo", "args"], capture_output=True, text=True).stdout
    names = set()
    for line in out.splitlines():
        if "rec_sys_kg.lightkg.train" in line and "--run-name" in line:
            names.add(line.split("--run-name")[1].split()[0])
    return names


def gpu_mem(gpu: int) -> tuple[int, int]:
    """(free MB, used MB) of one GPU."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits",
                          "-i", str(gpu)], capture_output=True, text=True).stdout.strip()
    try:
        free, used = (int(x) for x in out.split(","))
    except ValueError:
        return 0, 10**9
    return free, used


FULL_RUN = "full_base_s2020"
FULL_ARGS = ["--implementation", "gpu", "--full-data", "--max-epochs", "3", "--seed", "2020"]


def wanted_jobs():
    """Job order: seed 2020 of the 4 variants, the full-data run, then seeds 2021 and 2022."""
    jobs = [(f"{v}_s2020", v, 2020) for v in VARIANTS]
    jobs.append((FULL_RUN, "full", 2020))
    for seed in (2021, 2022):
        jobs += [(f"{v}_s{seed}", v, seed) for v in VARIANTS]
    return jobs


def effect_report() -> dict:
    eff = {}
    for v in VARIANTS:
        r = result(f"{v}_s2020")
        if r is not None:
            eff[v] = round(r["best_valid"]["ndcg@10"] - BASE_SEED2020_VALID, 4)
    return eff


def launch(gpu: int, name: str, variant: str, seed: int) -> None:
    log_path = ROOT / "runs" / "logs" / f"{name}.log"
    if log_path.exists():
        log_path.rename(log_path.with_suffix(f".old{int(time.time())}.log"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
               PYTHONPATH=f"{ROOT / 'src'}:{os.environ.get('PYTHONPATH', '')}")
    if variant == "full":
        cmd = [sys.executable, "-m", "rec_sys_kg.lightkg.train", *FULL_ARGS, "--wandb", "--run-name", name]
    else:
        cmd = [sys.executable, "-m", "rec_sys_kg.lightkg.train", *BASE_ARGS, "--seed", str(seed),
               *VARIANTS[variant], "--wandb", "--run-name", name]
    log(f"GPU {gpu}: START {name}")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(log_path, "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    children[name] = (proc, gpu)
    launched_at[gpu] = time.time()


def main() -> None:
    log("scheduler start")
    reported_eff = None
    while True:
        # 1. reap my own children, retry crashes once
        for name, (proc, gpu) in list(children.items()):
            code = proc.poll()
            if code is None:
                continue
            del children[name]
            r = result(name)
            if code == 0 and r is not None:
                if r.get("mode") == "full":
                    log(f"DONE {name}: full-data model, {r['epochs_run']} epochs, checkpoint {r['checkpoint']}")
                else:
                    log(f"DONE {name}: best epoch {r['best_epoch']}, {r['epochs_run']} epochs, "
                        f"valid ndcg@10 {r['best_valid']['ndcg@10']}")
            else:
                attempts[name] = attempts.get(name, 0) + 1
                if attempts[name] < 2:
                    log(f"CRASH {name} (exit {code}); will retry once from scratch")
                    shutil.rmtree(ROOT / "runs" / "lightkg" / "gpu" / name, ignore_errors=True)
                else:
                    failed.add(name)
                    log(f"FAILED {name} twice (exit {code}); giving up on it")
        jobs = wanted_jobs()
        eff = effect_report()
        if eff != reported_eff:
            log("seed-2020 valid ndcg@10 minus base (0.0915): " + ", ".join(f"{v}={e:+.4f}" for v, e in eff.items()))
            reported_eff = dict(eff)
        busy = running_names()
        todo = [j for j in jobs if result(j[0]) is None and j[0] not in busy and j[0] not in failed]
        # 2. start the next job on every idle GPU
        for gpu in GPUS:
            if not todo:
                break
            if time.time() - launched_at.get(gpu, 0) < START_GUARD_S:
                continue
            free, used = gpu_mem(gpu)
            # a GPU that already holds a run (~15 GB used) must never get a second one
            if free < MIN_FREE_MB or used > MAX_USED_MB:
                continue
            name, variant, seed = todo.pop(0)
            launch(gpu, name, variant, seed)
        # 3. finished?
        if not todo and not busy and not children:
            log(f"ALL DONE. failed={sorted(failed)}")
            return
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
