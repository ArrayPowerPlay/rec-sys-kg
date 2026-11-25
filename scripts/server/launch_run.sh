#!/usr/bin/env bash
# launch_run.sh - start ONE training run in the background on ONE chosen GPU.
#
# Purpose
# -------
# Every run on the shared 4-GPU server must have its own GPU, its own --run-name (separate
# checkpoint folder) and its own log file. This wrapper does those three things so the commands in
# docs/TRAINING.md section 3 stay short and cannot mix them up:
#   * refuses to start if the GPU has less free memory than MIN_FREE_MB (default 25000 MB,
#     what LightKG needs; LightGCN/Pop need much less, e.g. MIN_FREE_MB=4000);
#   * runs `python -m rec_sys_kg.lightkg.train ... --run-name <name>` with
#     CUDA_VISIBLE_DEVICES=<gpu> under nohup, adding --wandb unless NO_WANDB=1;
#   * writes the output to runs/logs/<name>.log and prints the PID.
# All other options are passed to train.py unchanged (--model, --implementation, --seed, --set ...).
#
# Usage (repo root, environment activated, see docs/SERVER_SETUP.md):
#   bash scripts/server/launch_run.sh <gpu> <run-name> [train.py options...]
#   bash scripts/server/launch_run.sh 0 tune_lr1e-4_s2020 --implementation gpu --max-epochs 50 \
#        --seed 2020 --set learning_rate=0.0001
# Follow:  tail -f runs/logs/<run-name>.log      Results:  python scripts/server/summarize_runs.py
set -euo pipefail

if [ "$#" -lt 2 ]; then
  sed -n '2,22p' "$0" >&2
  exit 2
fi
GPU="$1"; RUN_NAME="$2"; shift 2
MIN_FREE_MB="${MIN_FREE_MB:-25000}"

if [ ! -f src/rec_sys_kg/lightkg/train.py ]; then
  echo "Run this from the repository root." >&2; exit 1
fi
if ! python -c "import recbole" 2>/dev/null; then
  echo "RecBole not importable: activate envs/lightkg/.venv first (docs/SERVER_SETUP.md)." >&2; exit 1
fi
case " $* " in
  *" --run-name "*|*" --wandb "*) echo "Do not pass --run-name/--wandb; the wrapper sets them." >&2; exit 1 ;;
esac

LOG="runs/logs/${RUN_NAME}.log"
if [ -e "$LOG" ]; then
  echo "$LOG already exists: pick a new run name (or delete the old log on purpose)." >&2; exit 1
fi

FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')"
if [ "$FREE_MB" -lt "$MIN_FREE_MB" ]; then
  echo "GPU $GPU has only ${FREE_MB} MB free (< ${MIN_FREE_MB} MB). Check nvidia-smi." >&2; exit 1
fi

WANDB_FLAG="--wandb"
if [ "${NO_WANDB:-0}" = "1" ]; then WANDB_FLAG=""; fi

mkdir -p runs/logs
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES="$GPU" nohup python -m rec_sys_kg.lightkg.train "$@" $WANDB_FLAG \
  --run-name "$RUN_NAME" > "$LOG" 2>&1 &
echo "Started $RUN_NAME on GPU $GPU (free ${FREE_MB} MB), PID $!, log $LOG"
