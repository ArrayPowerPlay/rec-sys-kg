#!/usr/bin/env bash
# git_ssh_setup.sh - point THIS repo's git at the persistent SSH key on the GPU server.
#
# Purpose
# -------
# On the shared server HOME (/root) is reset on restart, but /home/jovyan/.ssh (key + config) is
# kept. Run this inside the repo after every restart; it is idempotent. It does what the manual
# commands do:
#   ssh -F /home/jovyan/.ssh/config -T git@github.com
#   git config core.sshCommand "ssh -F /home/jovyan/.ssh/config"
#   git config --get core.sshCommand
# and stops with an error if GitHub does not accept the key. Optional: set GIT_NAME / GIT_EMAIL in
# the environment to also store the commit identity in this repo's .git/config.
#
# Usage:  cd /home/jovyan/dinh/rec-sys-kg && bash scripts/server/git_ssh_setup.sh
set -euo pipefail

SSH_CONFIG="${SSH_CONFIG:-/home/jovyan/.ssh/config}"
if [ ! -f "$SSH_CONFIG" ]; then
  echo "Missing $SSH_CONFIG - do the one-time setup in docs/SERVER_SETUP.md first." >&2
  exit 1
fi
git rev-parse --is-inside-work-tree > /dev/null   # must run inside the repo

# `ssh -T` exits 1 even on success (GitHub gives no shell), so judge by its message instead.
reply="$(ssh -F "$SSH_CONFIG" -o StrictHostKeyChecking=accept-new -T git@github.com 2>&1 || true)"
echo "$reply"
if ! grep -q "successfully authenticated" <<< "$reply"; then
  echo "GitHub did not accept the key: check the deploy key and $SSH_CONFIG." >&2
  exit 1
fi

git config core.sshCommand "ssh -F $SSH_CONFIG"
[ -z "${GIT_NAME:-}" ] || git config user.name "$GIT_NAME"
[ -z "${GIT_EMAIL:-}" ] || git config user.email "$GIT_EMAIL"
git config --get core.sshCommand
echo "OK: git push/pull in $(pwd) now use $SSH_CONFIG"
