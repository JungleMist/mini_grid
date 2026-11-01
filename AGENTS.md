# Repository Guidelines

## Project Structure & Module Organization
This Python 3.11 project compares single-frame and four-frame PPO on MiniGrid DoorKey. `src/` contains environment wrappers, the CNN feature extractor, training, evaluation, metrics, paired comparisons, and trajectory visualization. `configs/baseline.yaml` and `configs/frame_stack.yaml` define the controlled experiments. `scripts/` provides batch runners; `tests/` contains pytest checks. Generated evidence belongs in `results/` and `checkpoints/`; figures, reports, slides, and videos belong in their corresponding directories. `docs/` holds the project proposal.

## Build, Test, and Development Commands
Run commands from the repository root after creating the environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Use a uniquely named smoke run to check the training pipeline:

```bash
python src/train_minigrid.py --total-steps 128 --n-steps 32 \
  --batch-size 16 --eval-interval 64 --eval-episodes 2 \
  --run-name smoke_check_01
```

`bash scripts/run_baseline.sh` and `bash scripts/run_improved.sh` each launch three full training seeds. `bash scripts/run_evaluation.sh baseline` evaluates final baseline checkpoints. Batch scripts default to `.venv/bin/python`; override with `PYTHON_BIN`. Full experiments require substantially more time than smoke checks.

## Coding Style & Naming Conventions
Use four-space indentation, `snake_case` for functions, variables, and modules, and `PascalCase` for classes. Follow existing import organization and keep experiment settings in YAML. No formatter or linter is configured. Preserve explicit validation and actionable error messages.

## Testing Guidelines
Use `tests/test_*.py` files and `test_*` functions. Cover changed behavior, especially observation shapes, frame resets, native rewards, exact budgets, RNG isolation, and evidence validation. Integration tests use short training runs and temporary directories. No numerical coverage threshold is configured; smoke success does not establish learning performance.

## Commit & Pull Request Guidelines
The limited Git history uses descriptive, imperative subjects such as “Implement K=4 experiment validation and paired comparison”; follow that style. PRs should explain the behavior changed, relevant configuration changes, and validation commands/results. Link applicable issues and include figures when visualization changes affect interpretation.

## Experiment Integrity
Never overwrite existing run evidence; choose a new run name. Keep baseline and improved settings identical except experiment name and frame stack. Use `final.zip` for final comparisons, preserve seed lists and provenance, and distinguish validation, independent testing, and smoke checks. Check assumptions and sources before making performance claims; report uncertainty and confounding variables.
