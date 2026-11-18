# MiniGrid course delivery review package

This package contains the course report, a 12-minute presentation, frozen figures, local run evidence, final models, source, and reproducibility instructions. It is a review package: the video is deferred, team contributions and rehearsal remain unconfirmed, course templates/rubrics are not yet supplied, and K=1/K=4 seeds 3–9 lack their complete local raw records.

## Files and evidence

- Report: `report/course_delivery_20261104/MiniGrid_Report.docx` and `.pdf`. Six main-text pages, one reference page, one contribution/AI appendix page.
- Deck: `slides/course_delivery_20261104/MiniGrid_12min_v3.pptx` and `.pdf`. Twelve main slides, two backups. Main speaker-note budgets total 720 seconds. Questions receive another 180 seconds. `speaker_notes.md` has Chinese delivery guidance and source pointers.
- Audited original cohort: `results/analysis/course_delivery_20261104_primary3`.
- Audited LSTM records and checkpoint hashes: `results/analysis/course_delivery_20261104_lstm`.
- Unified metrics, learning curves, four cases, inventory, selective replay and provenance: `results/analysis/course_delivery_20261104_evidence_v2`.
- Imported ten-seed control analysis: `results/analysis/paired_extension_20261101/comparison_cumulative10`. Raw control seeds 3–9 are not included because they were not found locally. Their historical audit is not a renewed local verification.
- `CONTRIBUTIONS.md`: team facts still to confirm. `STATUS.md`: P0–P4 completion and remaining items.

## Install and checks

From the extracted repository root, use Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-lstm.txt
MPLCONFIGDIR=/private/tmp/minigrid-mpl .venv/bin/python -m pytest -q
```

The macOS ARM64 lock file is platform-specific. Reported training used Linux CPU; per-run `environment.freeze.txt`, `runtime.json`, `config.yaml`, and `source/` preserve the actual run environment and code. Current source is not asserted identical to historical training snapshots. `source_state.json` identifies current revision and hashes of uncommitted source files included in the package.

## Training and evaluation

The README at repository root includes baseline/K=4/LSTM commands. Existing run evidence is protected against overwrite. Do not run full-training batch scripts into occupied seed directories. For a short pipeline check use a fresh name:

```bash
.venv/bin/python src/train_minigrid.py --total-steps 128 --n-steps 32 \
  --batch-size 16 --eval-interval 64 --eval-episodes 2 --run-name course_smoke_NEW
.venv/bin/python src/evaluate.py --model checkpoints/baseline/course_smoke_NEW/final.zip \
  --run-dir results/baseline/course_smoke_NEW --episodes 2 --trajectories
```

This smoke check does not estimate learning performance. No full training or remote execution was performed to prepare these artifacts.

## Recompute figures and tables

```bash
.venv/bin/python src/compare.py --baseline-dir results/baseline \
  --improved-dir results/improved --output-dir results/analysis/recomputed_primary3_NEW
.venv/bin/python src/compare_lstm.py \
  --reference-dir results/analysis/paired_extension_20261101/comparison_cumulative10 \
  --output-dir results/analysis/recomputed_lstm_NEW
MPLCONFIGDIR=/private/tmp/minigrid-mpl .venv/bin/python scripts/build_course_evidence.py \
  --output-dir results/analysis/recomputed_evidence_NEW
```

The figure builder reads the frozen `course_delivery_20261104_lstm` table and historical control curve table. It checks all 16 available final weights and selectively replays 16 episodes. It never connects to a server. Output directories must be new. `all_metrics.csv` retains mean, SD, and defined counts for every required metric. Table 1 means are rounded from `per_seed_metrics.csv`; successful-step means aggregate per-policy medians and omit only undefined metric values, not entire failed runs.

## Document authoring

Document authoring uses the Codex bundled runtime, separate from the pinned learning environment. Resolve its paths with the workspace dependency loader. In that Python environment, `python-docx` builds the report:

```bash
RUNTIME_PYTHON scripts/build_course_report.py --output report/NEW_NAME.docx
```

Replace `RUNTIME_PYTHON` with the resolved executable. The builder reads the frozen course evidence directory. Use the documents skill renderer for page review and PDF export.

The editable deck uses `@oai/artifact-tool`, not python-pptx. Link `scripts/course_deck/node_modules` to the resolved bundled Node package directory, export `RUNTIME_NODE_MODULES`, then run `scripts/course_deck/build_deck.mjs` using bundled Node. The script records its finalization checks under the private build directory and refuses to overwrite the final PPTX. For revisions choose a new filename in the builder. Its managed skill/runtime paths are Codex-environment-specific and must be resolved anew on another host. Export the resulting PPTX to PDF using bundled LibreOffice and inspect every page. Tables and the learning chart remain editable; the trajectory evidence embeds a raster image.

## Verification and limits

Observed locally: 52 tests passed, 14 dependency deprecation warnings. Sixteen model hashes match final-test records and models load. Sixteen replay episodes match success, length and return. This selective replay is not a full rerun. Report pages and slide previews were checked; native Microsoft PowerPoint editing, Canvas access, and a live team rehearsal were not performed.

The package intentionally contains no demonstration video. Complete that course requirement later. Confirm named contribution and AI-use statements, course template compliance, the deadline, and upload permissions before submission. Additional run products must be requested from the user in chat, without remote access.
