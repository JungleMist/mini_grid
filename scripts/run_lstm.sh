#!/usr/bin/env bash
# Manual local entry point. Never invoked automatically by the implementation.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
for seed in 0 1 2 3 4 5 6 7 8 9; do
  "$PYTHON_BIN" src/train_minigrid.py --config configs/lstm.yaml --seed "$seed"
  "$PYTHON_BIN" src/evaluate.py --model "checkpoints/lstm/seed_$seed/final.zip" \
    --run-dir "results/lstm/seed_$seed" --trajectories
  "$PYTHON_BIN" src/diagnose.py --model "checkpoints/lstm/seed_$seed/final.zip" \
    --run-dir "results/lstm/seed_$seed" --output-dir "results/development/lstm/seed_$seed"
done
