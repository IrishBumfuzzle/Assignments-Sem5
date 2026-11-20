#!/usr/bin/env bash
set -euo pipefail
REMOTE="${REMOTE:-ojas.k@ada}"
REMOTE_DIR="${REMOTE_DIR:-/home2/ojas.k/ANLP_a3}"
LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EXCLUDES=(--exclude '.git' --exclude '.venv/' --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '.superpowers/' --exclude '/wandb/' --exclude '/logs/' --exclude '/models/' --exclude '/results/' --exclude '/output/' --exclude '/data/' --exclude '*.pt')
case "${1:-push}" in
  push)
    ssh "$REMOTE" "mkdir -p '$REMOTE_DIR'/{data,logs,models,results,output}"
    rsync -az --delete "${EXCLUDES[@]}" "$LOCAL_DIR/" "$REMOTE:$REMOTE_DIR/"
    ;;
  push-data)
    rsync -az --partial --timeout=60 --exclude 'data.zip' "$LOCAL_DIR/data/" "$REMOTE:$REMOTE_DIR/data/"
    ;;
  pull)
    rsync -az "$REMOTE:$REMOTE_DIR/results/" "$LOCAL_DIR/results/"
    rsync -az "$REMOTE:$REMOTE_DIR/output/" "$LOCAL_DIR/output/"
    rsync -az "$REMOTE:$REMOTE_DIR/logs/" "$LOCAL_DIR/logs/"
    rsync -az "$REMOTE:$REMOTE_DIR/wandb/" "$LOCAL_DIR/wandb/" 2>/dev/null || true
    ;;
  pull-models)
    rsync -az "$REMOTE:$REMOTE_DIR/models/" "$LOCAL_DIR/models/"
    ;;
  *) echo "usage: sync.sh push|push-data|pull|pull-models"; exit 1 ;;
esac
