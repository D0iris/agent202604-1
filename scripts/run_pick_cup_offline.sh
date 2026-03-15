#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ $# -ge 1 ]]; then
  SESSION_DIR="$1"
else
  SESSION_DIR="$(find "$ROOT_DIR/dataset_v2/sessions" -maxdepth 1 -type d -name 'runtime_v2_pick_cup_*' | sort | tail -n 1)"
fi

if [[ -z "${SESSION_DIR:-}" || ! -d "$SESSION_DIR" ]]; then
  echo "No runtime_v2_pick_cup session found."
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
exec "$PYTHON_BIN" -m offline_pipeline.annotation_runner --session "$SESSION_DIR" --config configs/offline_pipeline.yaml
