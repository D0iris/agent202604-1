#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"

exec "$PYTHON_BIN" -m runtime_v2.main --config "$ROOT_DIR/configs/runtime_v2_llm_mock.yaml"

