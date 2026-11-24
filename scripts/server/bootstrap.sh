#!/usr/bin/env bash
# bootstrap.sh - restore git access and the repo on the shared GPU server after a restart.
#
# Purpose
# -------
# The server's /root (global git config) is lost on restart, but /home/jovyan/dinh is kept. This
# script lives next to the secrets file and is safe to run again and again (idempotent). It
#   1. reads /home/jovyan/dinh/.server_env (GH_USER, GH_TOKEN, GIT_NAME, GIT_EMAIL, WANDB_API_KEY),
#   2. rewrites the global git identity and a credential file so `git pull` / `git push` work,
#   3. clones the repo if missing (or fast-forwards it if present),
#   4. copies the training data into the repo if it was kept in /home/jovyan/dinh/lastfm1k_data.
# The token is never printed. See docs/SERVER_SETUP.md for the one-time setup.
#
# Usage:  bash /home/jovyan/dinh/bootstrap.sh
set -euo pipefail

BASE="${BASE:-/home/jovyan/dinh}"
REPO_DIR="$BASE/rec-sys-kg"
REPO_URL="${REPO_URL:-https://github.com/ArrayPowerPlay/rec-sys-kg.git}"
BRANCH="${BRANCH:-claude/chon-nguong-prj-1jk3np}"
ENV_FILE="$BASE/.server_env"
CRED_FILE="$BASE/.git-credentials"

if [ ! -f "$ENV_FILE" ]; then
  echo "Missing $ENV_FILE - create it first (see docs/SERVER_SETUP.md)." >&2
  exit 1
fi
set -a; source "$ENV_FILE"; set +a
: "${GH_USER:?GH_USER missing in .server_env}" "${GH_TOKEN:?GH_TOKEN missing in .server_env}"
: "${GIT_NAME:?GIT_NAME missing in .server_env}" "${GIT_EMAIL:?GIT_EMAIL missing in .server_env}"

# Git identity + credential helper that reads a file kept on the persistent disk.
umask 077
printf 'https://%s:%s@github.com\n' "$GH_USER" "$GH_TOKEN" > "$CRED_FILE"
git config --global user.name "$GIT_NAME"
git config --global user.email "$GIT_EMAIL"
git config --global credential.helper "store --file $CRED_FILE"
git config --global --add safe.directory "$REPO_DIR"

# Clone on first run, otherwise just fast-forward the current branch.
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone -b "$BRANCH" "$REPO_URL" "$REPO_DIR"
else
  git -C "$REPO_DIR" pull --ff-only
fi

# Training data is not in Git. Restore it from the kept copy if the repo has none.
DATA_DST="$REPO_DIR/data/processed/lastfm1k"
if [ ! -f "$DATA_DST/lastfm1k.train.inter" ] && [ -d "$BASE/lastfm1k_data" ]; then
  mkdir -p "$REPO_DIR/data/processed"
  cp -r "$BASE/lastfm1k_data" "$DATA_DST"
  echo "Copied data from $BASE/lastfm1k_data"
fi
[ -f "$DATA_DST/lastfm1k.train.inter" ] || echo "NOTE: $DATA_DST has no data yet - upload it (docs/SERVER_SETUP.md)."

echo "Ready: $REPO_DIR on branch $(git -C "$REPO_DIR" branch --show-current)"
echo "Next:  source $ENV_FILE   (loads WANDB_API_KEY into this shell)"
