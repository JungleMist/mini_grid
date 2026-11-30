# MiniGrid DoorKey Presentation — Speaker Notes & Timing Plan

- **Format:** 8-minute talk (480s across Slides 1–9) + 2-minute Q&A (Slides 10–13 as backups)
- **Template:** `docs/AIAA4220 Project 3 Presentation Template.pptx` (Slide 2 instructions deleted; 9 core slides in exact rubric order)
- **Synchronized Report:** `report/course_delivery_20261130/MiniGrid_Report.pdf` (`23673df`, 24GB Linux audit + 500-reset reserved evaluation)

## Slide 1: Does Four-Frame History Improve DoorKey Navigation?
- **Timing:** 15 s
- **Speaker:** Speaker 1 (Junhang SU)

- Timing: 15 seconds (8-minute talk + 2-minute Q&A; 9 core slides + 4 backup slides).
- Speaker 1 (Junhang SU): Introduce our research question — whether concatenating the four most recent local observations improves sparse-reward DoorKey navigation under a controlled 1M-step PPO budget on 24GB Linux.
- Before final submission, append both student IDs next to Chenhui LIU and Junhang SU (matching MiniGrid_Report.tex README).

## Slide 2: Task and testable hypothesis
- **Timing:** 30 s
- **Speaker:** Speaker 1 (Junhang SU)

- Timing: 30 seconds | Speaker 1 (Junhang SU).
- Explain the three sequential bottlenecks (pick up key K, toggle locked door D, reach goal G) under a forward-facing 3×7×7 symbolic view and sparse reward 1 - 0.9*t/H.
- State our single primary modification (K=4 frame stacking) and what evidence refutes the hypothesis (non-positive paired 6×6 gain or seed-level uncertainty / 95% CI spanning zero).
- Source: MiniGrid_Report.tex §1; Farama DoorKeyEnv documentation.

## Slide 3: Exact baseline and technical understanding
- **Timing:** 60 s
- **Speaker:** Speaker 1 (Junhang SU)

- Timing: 60 seconds | Speaker 1 (Junhang SU).
- Walk through the exact wrapper and CNN architecture from the Farama MiniGrid tutorial: ImgObsWrapper + VecTransposeImage produce 3×7×7 symbolic codes (no /255); three 2×2 stride-1 convolutions (16, 32, 64) feed 128 shared features and separate [64, 64] actor/critic heads.
- Highlight our disclosed implementation choice: rollout=2,000 and minibatch=100 (rather than 2,048/64) so complete PPO updates align with 50k checkpoints and exactly 1,000,000 steps.
- Source: MiniGrid_Report.tex §2.1–2.2; configs/baseline.yaml; src/feature_extractor.py.

## Slide 4: Baseline reproduction evidence
- **Timing:** 60 s
- **Speaker:** Speaker 1 (Junhang SU)

- Timing: 60 seconds | Speaker 1 (Junhang SU).
- Present the 24GB Linux baseline reproduction across seeds 0–2: 99%, 96%, and 90% on 6×6 (mean 95.0% ± 4.6%), crossing 80% validation by 100k–150k steps; zero-shot 8×8 transfer is 50%, 81%, and 21% (50.7% ± 30.0%).
- Emphasize our sanity check: an independent same-host rerun on the 24GB Linux server matched policy parameters, optimizer states, all 120 periodic checkpoints, 12,000 validation episodes, and 1,200 final test trajectories across all 6 primary runs.
- Source: MiniGrid_Report.tex §2.2–2.3, Fig. 1; data/validation_primary.csv.

## Slide 5: One controlled modification
- **Timing:** 60 s
- **Speaker:** Speaker 1 (Junhang SU) → handoff to Speaker 2 (Chenhui LIU)

- Timing: 60 seconds | Speaker 1 (Junhang SU), then hand off to Speaker 2 (Chenhui LIU) for protocol & results.
- Show how K=4 concatenates the four most recent 3×7×7 observations along the channel axis from oldest to newest, clearing history and zero-padding on episode reset.
- Explicitly note the handbook option (§3.1 Memory: frame stacking) and disclose the 576 extra Conv1 weights (167,096 → 167,672), so we interpret K=4 as a bounded combined intervention.
- Source: MiniGrid_Report.tex §3; configs/frame_stack.yaml; src/environments.py.

## Slide 6: Controlled experimental protocol
- **Timing:** 60 s
- **Speaker:** Speaker 2 (Chenhui LIU)

- Timing: 60 seconds | Speaker 2 (Chenhui LIU).
- Explain how training, validation, and final testing are strictly separated: validation runs in an isolated env preserving training RNG states and outside the 1M step budget; final claims use only final.zip.
- Highlight the two-tier design in the latest report: required paired seeds 0–2 plus extension seeds 0–9, tested on both the 100 original resets (20000–20099) and 500 reserved resets (40000–40499) per policy and map size.
- Source: MiniGrid_Report.tex §4.

## Slide 7: Quantitative results and interpretation
- **Timing:** 90 s
- **Speaker:** Speaker 2 (Chenhui LIU)

- Timing: 90 seconds | Speaker 2 (Chenhui LIU).
- Compare effect size against seed variation: on the prescribed 3 seeds, K=4 edges K=1 by +1.7 pp on 6×6 (96.7% vs 95.0%, paired diffs −7, +3, +9 pp, SD 8.1 pp), while losing −6.7 pp on 8×8 (−36, −7, +23 pp) and taking longer to cross 80% validation (450.0k vs 116.7k steps).
- Include all four 10-seed comparisons from Table 2: on 6×6, K=4 wins 7/10 original and 6/10 reserved pairs, but seed 7 reaches 0% throughout, making mean Δ −7.0 pp and −8.2 pp (both CIs span zero). On 8×8, K=4 loses 8/10 original (−19.3 pp, CI [−35.1, −3.6]) and 7/10 reserved pairs (−16.2 pp, CI [−33.3, +1.0]).
- Source: MiniGrid_Report.tex §5.1–5.2, Tables 1–3; data/linux_paired_summary.csv.

## Slide 8: Successes, failures and limitations
- **Timing:** 90 s (incl. 58s demo clip)
- **Speaker:** Speaker 2 (Chenhui LIU)

- Timing: 90 seconds (including the 58s recorded replay MiniGrid_DoorKey_Demo.mp4 when shown) | Speaker 2 (Chenhui LIU).
- Walk through the two opposing 8×8 pairs from Fig. 2: on seed 0 / reset 20022, K=1 reaches the goal in 17 steps (A) while K=4 stays at start and times out before pickup (B). On seed 2 / reset 20002, K=1 picks up K and opens D but stalls in front of D without crossing (C), whereas K=4 crosses and reaches G in 27 steps (D).
- Note clearly if playing MiniGrid_DoorKey_Demo.mp4: that 58s video was rendered from the earlier historical cohort (seed 0, resets 20000 & 20008; historical summary table at 0:41), whereas the slide figures and funnel show the audited 24GB Linux cohort.
- Source: MiniGrid_Report.tex §6, Fig. 2, Table 4; data/paired_8x8_cases.json; data/linux_funnel.json.

## Slide 9: Conclusion and questions
- **Timing:** 15 s (+ 2 min Q&A)
- **Speaker:** Both Speakers (Chenhui LIU & Junhang SU)

- Timing: 15 seconds conclusion + 2 minutes Q&A | Both team members.
- State the calibrated conclusion clearly: exact reproducibility on 24GB Linux, no persistent endpoint or transfer gain from 4-frame history across 10 seeds, and a concrete repeated-frame (4 × Iₜ) control to isolate the +576 first-layer weights.
- Source: MiniGrid_Report.tex §7 & Appendix A.

## Slide 10: Backup: three-seed primary metrics and 8×8 stage funnel
- **Timing:** Backup
- **Speaker:** Q&A Reference

- Backup Slide 10: Complete Table 1 (required 3-seed Linux metrics) and Table 4 stage & conditional transition rates.
- Source: MiniGrid_Report.tex Tables 1 & 4; data/linux_paired_summary.csv; data/linux_funnel.json.

## Slide 11: Backup: ten-seed per-seed breakdown and reserved test
- **Timing:** Backup
- **Speaker:** Q&A Reference

- Backup Slide 11: Exact seed-by-seed table from Report Table 3 plus cohort means from Table 2 across both 100 original resets (20000–20099) and 500 reserved resets (40000–40499).
- Source: MiniGrid_Report.tex Tables 2–3; data/linux_per_seed.csv; data/linux_reserved_per_seed.csv.

## Slide 12: Backup: exploratory CNN+LSTM comparison (historical cohort)
- **Timing:** Backup
- **Speaker:** Q&A Reference

- Backup Slide 12: Exploratory 10-seed RecurrentPPO (CNN+LSTM) comparison from report/LSTM_RESULTS_20261103.md and README.md.
- Keep cohorts strictly distinct from the 24GB Linux K=1 vs K=4 report.
- Source: README.md §历史结果与课程交付; report/LSTM_RESULTS_20261103.md; docs/LSTM_EXPERIMENT.md.

## Slide 13: Backup: reproducibility, audit, sources and AI disclosure
- **Timing:** Backup
- **Speaker:** Q&A Reference

- Backup Slide 13: Complete untruncated SHA-256, config list, official citations, and generative-AI disclosure aligned with Report Appendix A and Handbook §7.
- Source: MiniGrid_Report.tex References & Appendix A; report/course_delivery_20261130/README.md; README.md.
