#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
GROUP="${1:-baseline}"
if [[ "$GROUP" != baseline && "$GROUP" != improved ]]; then
  echo 'Usage: run_evaluation.sh [baseline|improved]' >&2
  exit 2
fi
for seed in 0 1 2; do
  "$PYTHON_BIN" src/evaluate.py \
    --model "checkpoints/$GROUP/seed_$seed/final.zip" \
    --run-dir "results/$GROUP/seed_$seed" --trajectories
done
