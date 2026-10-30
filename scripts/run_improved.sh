#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
for seed in 0 1 2; do
  "$PYTHON_BIN" src/train_minigrid.py --config configs/frame_stack.yaml --seed "$seed" "$@"
done
