# Does Four-Frame History Improve MiniGrid DoorKey Navigation?

**AIAA 4220 Final Simulation Project · Chenhui Liu and Junhang Su**

A DoorKey agent sees a local view of the grid as it searches for the key, unlocks the door, and navigates to the goal. We tested whether giving a proximal policy optimization (PPO) agent its four most recent observations improves success over a single observation. Across ten paired training seeds, the single-frame policy had higher mean success on both the 6×6 training task and zero-shot transfer to 8×8. The size of the difference varied across training seeds.

## Project deliverables

| Material | What to open |
| --- | --- |
| Final report | [Report (PDF)](report/course_delivery_20261130/MiniGrid_Report.pdf) with the experimental design, paired results, and failure analysis. [LaTeX source, figures, and tables](report/course_delivery_20261130/) are included. |
| Presentation and demo | Open the [PowerPoint deck](slides/course_delivery_20261130/MiniGrid_Presentation.pptx) in slide-show mode to play the embedded demo on slide 9. It replays two 8×8 layouts from a separate set of trained policies. The quantitative results below come from the Linux experiment. |
| Data behind the results | [Original per-seed scores](report/course_delivery_20261130/data/linux_per_seed.csv), [reserved per-seed scores](report/course_delivery_20261130/data/linux_reserved_per_seed.csv), and [paired estimates and intervals](report/course_delivery_20261130/data/linux_paired_summary.csv). |

## Final results

Success is the fraction of episodes in which the agent reaches the goal. The table averages each policy's success rate across ten training seeds (0–9). The paired difference is four-frame minus single-frame success, in percentage points (pp). Its 95% bootstrap interval resamples the ten training-seed pairs. Both test sets evaluate the same 20 frozen policies.

| Test resets per policy and size | Grid | Single frame | Four frames | Paired difference (pp) | 95% interval (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| 100 original | 6×6 | 92.5% | 85.5% | −7.0 | [−27.2, +5.3] |
| 500 reserved | 6×6 | 94.3% | 86.1% | −8.2 | [−29.3, +4.5] |
| 100 original | 8×8 | 58.1% | 38.8% | −19.3 | [−35.1, −3.6] |
| 500 reserved | 8×8 | 56.5% | 40.2% | −16.2 | [−33.3, +1.0] |

The course-prescribed comparison used the first three seed pairs. On the original test, 6×6 success averaged 95.0% with one frame and 96.7% with four. The paired differences were −7, +3, and +9 pp. On 8×8, the corresponding means were 50.7% and 44.0%. In the full ten-pair comparison, the original 8×8 interval lay entirely below zero. The reserved 8×8 test also favored one frame on average, with an interval that includes zero.

## What was compared

- **Observation and policy.** Each frame is a 7×7 local view with three symbolic channels for object, color, and state. The CNN receives these codes at their native scale. The baseline uses the current frame. The four-frame policy stacks observations oldest to newest and zero-pads the history at reset. Its wider first convolution adds 576 weights, so the comparison measures both added history and a small change in model capacity. [Environment wrappers](src/environments.py) · [CNN](src/feature_extractor.py)
- **Training.** Each policy trained on 6×6 for exactly 1,000,000 environment steps with the native DoorKey reward, one CPU environment, and one PyTorch thread. Both methods use 2,000-step rollouts and minibatches of 100. Every 50,000 steps, the trainer validates on 100 fixed 6×6 resets (10000–10099) in a separate environment. [Single-frame configuration](configs/baseline.yaml) · [Four-frame configuration](configs/frame_stack.yaml) · [Trainer](src/train_minigrid.py)
- **Final evaluation.** The evaluator loads the budget-endpoint checkpoint (`final.zip`) and takes deterministic actions on both sizes. Both methods share reset seeds 20000–20099 for the original test and 40000–40499 for the reserved test. Transfer to 8×8 changes both the layout distribution and the episode limit (360 steps on 6×6, 640 on 8×8). [Evaluator](src/evaluate.py)
- **Reproduction audit.** For both methods and seeds 0–2, an independent rerun on the same Linux host matched policy parameters and optimizer states at all 120 periodic checkpoints and six endpoints. The audit also matched 12,000 validation episode records and 1,200 final test trajectories. [Report, §2.2](report/course_delivery_20261130/MiniGrid_Report.pdf)

The repository also includes an exploratory CNN+LSTM implementation using recurrent PPO. Its configuration and runner are documented separately. [LSTM experiment](docs/LSTM_EXPERIMENT.md)

## Reproduce the experiments

### Run the required three-seed comparison

From the root of a fresh checkout, create a Python 3.11 environment. The full requirements include the recurrent PPO dependency used by the test suite.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lstm.txt
python -m pytest -q
```

The following commands train six policies, test their final checkpoints on both grid sizes, and write the paired comparison. The batch scripts use `.venv/bin/python` by default. Use a fresh checkout for a repeat because training, evaluation, and comparison each require new output paths.

```bash
bash scripts/run_baseline.sh
bash scripts/run_improved.sh
bash scripts/run_evaluation.sh baseline
bash scripts/run_evaluation.sh improved
python src/compare.py --output-dir results/analysis/primary_three
```

Each run writes its endpoint to `checkpoints/<group>/seed_<n>/final.zip` and its test episodes to `results/<group>/seed_<n>/test/final/`. In the comparison directory, `per_seed_metrics.csv` contains individual scores, `paired_differences.csv` contains within-seed differences, and `audit.json` records the input checks. The directory name `improved` identifies the four-frame configuration.

### Reproduce the ten-seed Linux results and reserved test

The separately distributed evidence archive, `MiniGrid_24GB_复跑证据.zip`, contains the 20 final checkpoints, per-episode records, Linux environment details, and replication scripts. Its published SHA-256 is `a02ee4b6037c1358a7be0a93e788952ed95536a691971e0bd23852671c48d97b`. To inspect the reported scores directly, use the CSV files linked above.

For a full rerun, start in a separate, fresh checkout of training revision `23673dfb45f2124ec1cdcb086eaf776540fe5ce1`. Match the Linux environment recorded in a run's `runtime.json` and `environment.freeze.txt`, activate it, and set `evidence_dir` to the extracted directory containing `replication_tools/`. Adjust `workers` for the available CPU and memory.

```bash
evidence_dir=/absolute/path/to/unpacked-linux-evidence
revision=23673dfb45f2124ec1cdcb086eaf776540fe5ce1
workers=2
analysis_dir=results/analysis/linux_ten_seeds

python "$evidence_dir/replication_tools/run_minigrid_repeats.py" . \
  --source-revision "$revision" --workers "$workers"
python src/compare.py --training-seeds 0 1 2 3 4 5 6 7 8 9 \
  --output-dir "$analysis_dir"
python "$evidence_dir/replication_tools/summarize_minigrid_repeats.py" \
  "$analysis_dir/paired_differences.csv" "$analysis_dir/paired_cohort_summary.csv"

python "$evidence_dir/replication_tools/run_minigrid_holdout.py" . reserved_500 \
  --workers "$workers"
python "$evidence_dir/replication_tools/audit_minigrid_holdout.py" . reserved_500 \
  "$analysis_dir/paired_differences.csv" reserved_500/analysis
```
