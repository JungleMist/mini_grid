# P0–P4 execution status

Date: 2026-11-04. Local work only. Video deferred. Presentation budget fixed to 12+3 minutes by user instruction.

| Stage | Completed work | Remaining requirement |
|---|---|---|
| P0 | Re-audited original 3-seed comparison and 10-seed LSTM, verified 16 final weights and loading, source/provenance inventory | Raw K=1/K=4 seed 3–9 directories and final weights; course templates/rubrics; deadline; CPU model if available |
| P1 | Unified per-seed/full metric tables, learning curves, final success figure, paired intervals preserved, figure scripts | Re-audit missing raw extension records when supplied |
| P2 | Two successes and two failures with fixed identities and observed milestones | Video deliberately deferred |
| P3 | Six-page main report plus references/appendix, 12 main slides plus 2 backups, 720-second plan, notes and PDF exports | Team names/contributions, supplied-template/rubric alignment, human content sign-off and rehearsal |
| P4 | Updated README, reproducible figure entry, archive with raw local evidence and final models, hash manifest, extraction/import/CLI smoke checks | Actual fresh dependency installation on a separate machine; team rehearsal; Canvas upload/access checks; deferred video |

## Specific missing run products

For each of baseline and improved, seeds 3–9: complete `results/<group>/seed_<seed>/` including status, summary, runtime, environment.freeze.txt, config.yaml, evaluation_seeds.json, source/source_hashes, all 20 validation per-episode CSVs and validation.csv, train.monitor.csv and PPO progress logs, `test/final/` episode CSVs, summary and trajectory JSONs; plus matching `checkpoints/<group>/seed_<seed>/final.zip`. Existing alternative local locations are sufficient if supplied. No new experiment is requested and no server operation is authorized by this checklist.

Optional stronger hardware provenance: CPU model and relevant run-time load information from existing records. Missing details must remain disclosed if unavailable.
