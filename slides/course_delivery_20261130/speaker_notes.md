# MiniGrid DoorKey Presentation — Verbatim Script (~150 wpm)

- **Format:** 8-minute talk (480 s across Slides 1–10, ~150 wpm) + 2-minute Q&A (Slides 11–14 as backups)
- **Deck:** `slides/course_delivery_20261130/MiniGrid_Presentation.pptx` (14 slides, including Slide 9 embedded 58s video)
- **Synchronized Report:** `report/course_delivery_20261130/MiniGrid_Report.pdf` (`23673df`, 24GB Linux audit + 500-reset reserved evaluation)

## Timing & Word-Count Summary

| Slide | Title | Speaker | Timing | Words | Pace |
|---:|---|---|---:|---:|---:|
| 1 | Does Four-Frame History Improve DoorKey Navigation? | Speaker 1 (Junhang SU) | 15 s | 38 | 152.0 wpm |
| 2 | Task and testable hypothesis | Speaker 1 (Junhang SU) | 30 s | 77 | 154.0 wpm |
| 3 | Exact baseline and technical understanding | Speaker 1 (Junhang SU) | 55 s | 136 | 148.4 wpm |
| 4 | Baseline reproduction evidence | Speaker 1 (Junhang SU) | 55 s | 133 | 145.1 wpm |
| 5 | One controlled modification | Speaker 1 (Junhang SU) -> Handoff to Speaker 2 (Chenhui LIU) | 55 s | 136 | 148.4 wpm |
| 6 | Controlled experimental protocol | Speaker 2 (Chenhui LIU) | 55 s | 135 | 147.3 wpm |
| 7 | Quantitative results and interpretation | Speaker 2 (Chenhui LIU) | 80 s | 199 | 149.2 wpm |
| 8 | Successes, failures and limitations | Speaker 2 (Chenhui LIU) | 55 s | 139 | 151.6 wpm |
| 9 | Demo | Speaker 2 (Chenhui LIU) | 60 s | 136 | 136.0 wpm |
| 10 | Conclusion and questions | Speaker 2 (Chenhui LIU) & Speaker 1 (Junhang SU) | 20 s | 52 | 156.0 wpm |
| 11 | Backup: three-seed primary metrics and 8×8 stage funnel | Q&A Reference | Backup (~31 s) | 78 | ~150.0 wpm |
| 12 | Backup: ten-seed per-seed breakdown and reserved test | Q&A Reference | Backup (~35 s) | 87 | ~150.0 wpm |
| 13 | Backup: exploratory CNN+LSTM comparison (historical cohort) | Q&A Reference | Backup (~31 s) | 78 | ~150.0 wpm |
| 14 | Backup: reproducibility, audit, sources and AI disclosure | Q&A Reference | Backup (~31 s) | 78 | ~150.0 wpm |
| **1–5** | **Speaker 1 Total (Junhang SU)** | **Speaker 1** | **210 s (3m 30s)** | **520** | **148.6 wpm** |
| **6–10** | **Speaker 2 + Closing (Chenhui LIU & Both)** | **Speaker 2 / Both** | **270 s (4m 30s)** | **661** | **146.9 wpm** |
| **1–10** | **Core Talk Total** | **Both Speakers** | **480 s (8m 00s)** | **1181** | **147.6 wpm** |

---

## Slide 1: Does Four-Frame History Improve DoorKey Navigation?
- **Timing:** 15 s (38 words, 152.0 wpm)
- **Speaker:** Speaker 1 (Junhang SU)
- **Prep Note:** Before final submission, ensure both student IDs appear next to Chenhui LIU and Junhang SU if required.

Hello everyone. I am Junhang Su, presenting with Chenhui Liu for our Track 1 project on MiniGrid DoorKey.

We ask whether stacking four recent local observations improves sparse-reward navigation under a controlled one-million-step PPO budget on 24-gigabyte Linux.

## Slide 2: Task and testable hypothesis
- **Timing:** 30 s (77 words, 154.0 wpm)
- **Speaker:** Speaker 1 (Junhang SU)

DoorKey is partially observable: the agent sees a forward 3x7x7 symbolic view—object, color, and state—with seven discrete actions and no full map, direction, or mission.

To win the sparse reward, 1 minus 0.9 times t over H, it must grab the key, unlock the door, and reach the goal.

We train on 6x6, test zero-shot on 8x8, and test whether K=4 frame stacking raises final 6x6 success, refuted if paired gains are non-positive or intervals cross zero.

## Slide 3: Exact baseline and technical understanding
- **Timing:** 55 s (136 words, 148.4 wpm)
- **Speaker:** Speaker 1 (Junhang SU)

Our K=1 baseline follows the official Farama MiniGrid Stable-Baselines3 tutorial.

ImgObsWrapper and VecTransposeImage pass raw integer symbolic codes of shape 3 by 7 by 7 directly into the CNN without dividing by 255.

Three 2 by 2 stride-1 convolutions with 16, 32, and 64 channels produce 128 shared features, feeding separate 64-by-64 actor and critic heads, totaling 167,096 policy parameters.

We preserve the exact PPO hyperparameters: learning rate 3e-4, gamma 0.99, GAE lambda 0.95, clip 0.2, ten epochs per rollout, zero entropy bonus, value coefficient 0.5, and strictly native sparse rewards with no shaping or normalization.

One disclosed adaptation: we set n_steps to 2,000 and batch_size to 100, instead of 2,048 and 64, so complete updates align with 50k checkpoints and exactly one million steps on our frozen 24-gigabyte Xeon Platinum 8352V Linux setup, revision 23673df.

## Slide 4: Baseline reproduction evidence
- **Timing:** 55 s (133 words, 145.1 wpm)
- **Speaker:** Speaker 1 (Junhang SU)

Here is our 24-gigabyte Linux baseline reproduction across required training seeds 0, 1, and 2.

Final 6 by 6 test success reaches 99%, 96%, and 90%, giving a mean of 95.0% plus or minus 4.6%.

All three seeds learn rapidly, crossing the 80% validation threshold by 100k, 100k, and 150k steps, with a normalized validation AUC of 0.893.

On zero-shot 8 by 8 transfer, success is 50%, 81%, and 21%, averaging 50.7% plus or minus 30.0%, with a mean return of 0.494 and a median of 16.7 successful steps.

To verify full determinism, we ran an independent same-host rerun on the 24-gigabyte Linux server. Across all six primary K=1 and K=4 runs, every policy parameter, optimizer state, all 120 periodic checkpoints, 12,000 validation episodes, and 1,200 final test trajectories matched bit for bit.

## Slide 5: One controlled modification
- **Timing:** 55 s (136 words, 148.4 wpm)
- **Speaker:** Speaker 1 (Junhang SU) -> Handoff to Speaker 2 (Chenhui LIU)

Following course handbook section 3.1 on memory via frame stacking, our single controlled modification concatenates the four most recent 3 by 7 by 7 observations along the channel axis, ordered from oldest, t minus 3, to newest, t, forming a 12 by 7 by 7 tensor.

Whenever an episode resets, the stack clears and zero-pads earlier slots so history never leaks across episodes.

In principle, ordered frames expose recent movement, rotation, key pickup, and door-toggle transitions that single observations hide.

For full transparency, widening the first convolutional layer from 3 to 12 input channels adds 576 parameters, raising the total from 167,096 to 167,672, a 0.34% increase, while deeper layers, native rewards, PPO hyperparameters, and training seeds remain identical.

We therefore interpret K=4 as a bounded combined intervention. Now Chenhui will cover our protocol and results.

## Slide 6: Controlled experimental protocol
- **Timing:** 55 s (135 words, 147.3 wpm)
- **Speaker:** Speaker 2 (Chenhui LIU)

Thank you, Junhang. Our protocol strictly separates training, validation, and final testing.

Each run trains for exactly one million steps on 6 by 6. Every 50k steps, validation evaluates 100 fixed 6 by 6 resets, seeds 10000 to 10099, in an RNG-isolated environment outside the training budget.

Crucially, we never cherry-pick validation peaks: all final numbers evaluate the deterministic 1-million-step endpoint, final.zip, and 8 by 8 evaluation is pure zero-shot transfer.

We use a two-tier design: required paired seeds 0 to 2 plus extension seeds 3 to 9, tested on both 100 original resets, 20000 to 20099, and 500 reserved resets, 40000 to 40499.

Because episodes are nested inside each policy, the training seed is our independent statistical unit, using sample standard deviation for three seeds and 20,000 paired percentile bootstrap draws for ten seeds.

## Slide 7: Quantitative results and interpretation
- **Timing:** 80 s (199 words, 149.2 wpm)
- **Speaker:** Speaker 2 (Chenhui LIU)

Turning to the quantitative results, the evidence refutes our hypothesis.

On the three required seeds, K=4 edges K=1 by only plus 1.7 percentage points on 6 by 6, 96.7% versus 95.0%, with paired differences of minus 7, plus 3, and plus 9 percentage points and a standard deviation of 8.1.

Yet K=4 slows learning markedly: crossing 80% validation takes 450.0k steps versus 116.7k, validation AUC drops from 0.893 to 0.634, and 8 by 8 transfer drops minus 6.7 percentage points with longer paths, 27.8 steps versus 16.7.

Extending to all ten seeds shows that seed variance dominates any local gain.

On 6 by 6, K=4 wins 7 of 10 original pairs and 6 of 10 reserved pairs, but seed 7 stays at 0% on every split. Mean paired differences turn negative: minus 7.0 percentage points on original resets, 95% confidence interval minus 27.2 to plus 5.3, and minus 8.2 on reserved resets, interval minus 29.3 to plus 4.5.

On 8 by 8 transfer, K=4 loses 8 of 10 original pairs at minus 19.3 percentage points, confidence interval minus 35.1 to minus 3.6, and loses 7 of 10 reserved pairs at minus 16.2 percentage points, minus 33.3 to plus 1.0.

## Slide 8: Successes, failures and limitations
- **Timing:** 55 s (139 words, 151.6 wpm)
- **Speaker:** Speaker 2 (Chenhui LIU)

To diagnose why policies succeed or fail, we examine paired 8 by 8 trajectories from the audited 24-gigabyte Linux cohort.

On seed 0, reset 20022, K=1 reaches the goal in 17 steps in panel A, while K=4 stalls near the start and times out before pickup in panel B.

Conversely, on seed 2, reset 20002, K=1 grabs the key and opens the door but stalls before crossing in panel C, whereas K=4 crosses and reaches the goal in 27 steps in panel D.

Across 300 required 8 by 8 episodes, K=4 reaches key pickup less often, 239 versus 278, with lower goal conversion after crossing, 84.6% versus 94.4%.

Key limitations include wide ten-seed intervals, 576 extra Conv1 weights, and coupled layout-horizon shifts. Next diagnostics should log near-key visits, pickup attempts, and post-door progress. Let us watch our 58-second demo.

## Slide 9: Demo
- **Timing:** 60 s (136 words, 136.0 wpm)
- **Speaker:** Speaker 2 (Chenhui LIU)

[0:00-0:07] This 58-second replay comes from our earlier historical cohort, seed 0 on 8 by 8 test resets 20000 and 20008, kept distinct from the audited Linux figures.

[0:07-0:24] In the first pair, test seed 20000, both policies start on the exact same map. K=1 picks up the key, unlocks the door, and reaches the green goal, while K=4 loops without acquiring the key and times out.

[0:24-0:41] In the second pair, test seed 20008, the outcome reverses: K=1 times out before picking up the key, whereas K=4 completes the full key, door, and goal chain.

[0:41-0:52] As the historical ten-seed summary table shows, isolated replays do not prove an advantage: every paired bootstrap confidence interval still crosses zero.

[0:52-0:58] Overall, successful runs execute the full chain, failures mostly stall before key pickup, and four-frame history shows no reliable transfer benefit.

## Slide 10: Conclusion and questions
- **Timing:** 20 s (52 words, 156.0 wpm)
- **Speaker:** Speaker 2 (Chenhui LIU) & Speaker 1 (Junhang SU)

To conclude: our 24-gigabyte Linux audit reproduced all six primary runs identically, and across ten seeds, four-frame stacking yields no persistent 6 by 6 or 8 by 8 gain.

Next, a repeated-current-frame control, 4 times I_t, will isolate temporal history from the 576 extra Conv1 weights.

Thank you; we welcome your questions.

## Slide 11: Backup: three-seed primary metrics and 8×8 stage funnel
- **Timing:** Backup Q&A (78 words, ~31 s at 150 wpm)
- **Speaker:** Q&A Reference

On the three required Linux seeds 0, 1, and 2, K=1 achieves 95.0% final 6 by 6 success versus 96.7% for K=4, with mean returns of 0.920 versus 0.927 and median steps of 12.0 versus 15.2.

However, K=1 learns much faster: seeds cross 80% validation at 116.7k steps on average versus 450.0k for K=4.

In the 300-episode 8 by 8 funnel, K=4 drops mainly at key pickup, 79.7% versus 92.7%, while conditional door opening and crossing stay comparable.

## Slide 12: Backup: ten-seed per-seed breakdown and reserved test
- **Timing:** Backup Q&A (87 words, ~35 s at 150 wpm)
- **Speaker:** Q&A Reference

This table breaks down all ten seeds across the 100 original resets and 500 reserved resets.

K=4 improves 7 of 10 original 6 by 6 pairs and reaches 99% to 100% on five seeds, yet seed 7 stays at 0.0% across every validation and test split, pulling 6 by 6 means down to 85.5% original and 86.1% reserved versus 92.5% and 94.3%.

On 8 by 8, K=4 loses 8 of 10 original pairs and 7 of 10 reserved pairs, with validation AUC falling from 0.834 to 0.677.

## Slide 13: Backup: exploratory CNN+LSTM comparison (historical cohort)
- **Timing:** Backup Q&A (78 words, ~31 s at 150 wpm)
- **Speaker:** Q&A Reference

In a separate historical cohort—never mixed with the 24-gigabyte Linux K=1 versus K=4 audit—we also ran 10 seeds of RecurrentPPO with separate 128-unit actor and critic LSTMs, totaling 431,288 parameters.

CNN plus LSTM averaged 57.7% on 6 by 6 and 39.9% on 8 by 8, taking 113.4 minutes per seed, about 3.6 times slower than feedforward PPO.

Four of ten LSTM seeds stayed at 0% validation despite sparse positive training episodes, reflecting sequence-optimization sensitivity under default PPO settings.

## Slide 14: Backup: reproducibility, audit, sources and AI disclosure
- **Timing:** Backup Q&A (78 words, ~31 s at 150 wpm)
- **Speaker:** Q&A Reference

All main-talk numbers come from the audited 24-gigabyte Linux archive at commit 23673df, backed by its full SHA-256 hash, frozen environment manifest, 20 final.zip weights, and per-episode logs.

Our same-host audit matched 6 pairs across 120 checkpoints, 12,000 validation episodes, and 1,200 test episodes, plus the 500-reset reserved holdout.

Per Handbook section 7, OpenAI Codex assisted with code, debugging, Linux execution, plotting, and LaTeX typesetting, while Antigravity assisted slide synchronization; all metrics were independently recomputed from episode records.
