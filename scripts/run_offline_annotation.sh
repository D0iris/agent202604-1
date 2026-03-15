#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <session_dir> [config_path]"
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"

if [[ $# -ge 2 ]]; then
  exec "$PYTHON_BIN" -m offline_pipeline.annotation_runner --session "$1" --config "$2"
fi

exec "$PYTHON_BIN" -m offline_pipeline.annotation_runner --session "$1"
