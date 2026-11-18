# Repository Guidelines

## Project Structure & Module Organization
This Python 3.11 project (AIAA 4220 course project) compares three methods on MiniGrid DoorKey: single-frame PPO (baseline), four-frame stacked PPO (improved), and CNN+LSTM recurrent PPO — trained on 6×6, tested on 6×6 and 8×8. `src/` contains environment wrappers, the CNN feature extractor, training (`train_minigrid.py`), evaluation (`evaluate.py`), development diagnostics (`diagnose.py`), paired comparisons (`compare.py`, `compare_lstm.py`), metrics, and trajectory visualization. `configs/` holds per-method YAML (`baseline.yaml`, `frame_stack.yaml`, `lstm.yaml`) plus extension-seed configs (`extension_*.yaml`). `scripts/` provides batch runners, evidence/report/deck/video builders, and delivery packaging; `tests/` contains pytest checks. Gitignored generated evidence lives in `results/`, `checkpoints/`, and `videos/`; committed deliverables live in `report/`, `slides/`, and `delivery/`. `docs/` holds the proposal, course handbook/rubrics, and `LSTM_EXPERIMENT.md` (read it before changing LSTM training). The README is written in Chinese — keep it that way when editing.

## Build, Test, and Development Commands
Run commands from the repository root after creating the environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lstm.txt  # full install incl. sb3-contrib; requirements.txt covers feedforward PPO only
python -m pytest -q
```

`requirements-macos-arm64.lock.txt` pins the exact validated macOS ARM64 environment; it is not a cross-platform CUDA lock file.

Use a uniquely named smoke run to check the training pipeline:

```bash
python src/train_minigrid.py --total-steps 128 --n-steps 32 \
  --batch-size 16 --eval-interval 64 --eval-episodes 2 \
  --run-name smoke_check_01
```

`bash scripts/run_baseline.sh` and `bash scripts/run_improved.sh` each launch three full training seeds. `bash scripts/run_lstm.sh` trains ten LSTM seeds, each followed by final testing and development diagnostics. `scripts/run_extension.py` extends K=1/K=4 to seeds 0–9 and must run from a fresh project snapshot with `--legacy-root` pointing at the original. `bash scripts/run_evaluation.sh baseline|improved` evaluates final checkpoints. Batch scripts default to `.venv/bin/python`; override with `PYTHON_BIN`. Full experiments require substantially more time than smoke checks.

## Experiment Facts & Gotchas

- Training is CPU-only with a single env and a single PyTorch thread; budget is 1M steps with checkpoints every 50K (20 checkpoints).
- Seed lists: primary K=1/K=4 use training seeds 0–2; extension and LSTM use 0–9. Validation seeds 10000–10099, final test seeds 20000–20099, development seeds 30000–30199.
- `--n-steps` and `--batch-size` CLI overrides are smoke-test-only; formal values live in YAML and must divide the step budget exactly or training refuses to start (SB3 `total_timesteps` is a lower bound).
- LSTM (`--algo recurrent_ppo`) needs sb3-contrib==2.7.0 from `requirements-lstm.txt`; `src/algorithms.py` raises a pointed ImportError otherwise, and models reject configs whose metadata doesn't match.
- Observation pipeline: raw 7×7 dict obs → `ImgObsWrapper` → `EpisodeOutcome` → `Monitor` → `DummyVecEnv` → `VecTransposeImage` → `(3,7,7)`. Symbolic object/color/state values are NOT divided by 255.
- Every run, evaluation, analysis, and figure output path must be new — scripts refuse to overwrite existing directories. Interrupted runs are kept as `failed` and must be rerun in full under a new name; there is no checkpoint resume.
- Final performance claims come only from `final.zip` (budget endpoint), never a validation-selected checkpoint.

## Coding Style & Naming Conventions
Use four-space indentation, `snake_case` for functions, variables, and modules, and `PascalCase` for classes. Follow existing import organization and keep experiment settings in YAML. No formatter or linter is configured. Preserve explicit validation and actionable error messages.

## Testing Guidelines
Use `tests/test_*.py` files and `test_*` functions. Cover changed behavior, especially observation shapes, frame resets, native rewards, exact budgets, RNG isolation, and evidence validation. Integration tests use short training runs and temporary directories. No numerical coverage threshold is configured; smoke success does not establish learning performance.

## Commit & Pull Request Guidelines
The limited Git history uses descriptive, imperative subjects such as “Implement K=4 experiment validation and paired comparison”; follow that style. PRs should explain the behavior changed, relevant configuration changes, and validation commands/results. Link applicable issues and include figures when visualization changes affect interpretation.

## Experiment Integrity
Never overwrite existing run evidence; choose a new run name. Keep compared groups' settings identical except the manipulated variable (frame stack or recurrence). Use `final.zip` for final comparisons, preserve seed lists and provenance, and distinguish validation, independent testing, development diagnostics, and smoke checks. Check assumptions and sources before making performance claims; report uncertainty and confounding variables.
