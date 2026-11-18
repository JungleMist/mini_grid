## 1 Memory and stability in DoorKey

30 seconds

开场 30 秒。研究问题是短历史是否在固定预算下改善局部可观测导航。主改动是 K=4。结论是收益不稳定，种子扩展改变了最初印象。

Source: Course handbook §3.1; comparison_cumulative10/per_seed_metrics.csv

## 2 Sparse reward spans several task stages

60 seconds

60 秒。解释钥匙、门、终点。策略只见局部7×7符号图。8×8只测试，没有训练。原生回报与成功和速度耦合。

Source: Handbook §3.1; configs/baseline.yaml; src/environments.py

## 3 The baseline follows the tutorial CNN

60 seconds

60 秒。讲清卷积、128维特征、64/64头。没有全图、方向或mission输入。2000/100是精确预算所需的公开偏离。

Source: src/feature_extractor.py; configs/baseline.yaml; https://minigrid.farama.org/content/training/

## 4 Four frames test a bounded memory hypothesis

65 seconds

65 秒。假设是缓解当前观测歧义，提高6×6成功率。四帧从旧到新，reset清空。首层增加576个参数，小容量差异仍不能完全隔离时序因果。

Source: configs/frame_stack.yaml; src/environments.py; src/feature_extractor.py

## 5 The comparison freezes budget and evaluation

65 seconds

65 秒。三种子是课程原设计，扩为十对。所有final而不是best。验证和测试列表固定且已观察，不能再称新盲测。

Source: configs/extension_baseline.yaml; evaluation_seeds.json; src/evaluate.py

## 6 The ten-seed extension changes the interpretation

65 seconds

65 秒。先看前三种子，再看十种子，8×8差值从+10变为-1.8。不能选有利的三种子结果作为唯一最终结论。两批都保留。

Source: course_delivery_20261104_primary3/aggregate_metrics.csv; comparison_cumulative10/aggregate_metrics.csv

## 7 Endpoint gains remain uncertain across seeds

70 seconds

70 秒。表中是均值加样本标准差，CI是配对差的区间，两者不同。区间跨零既不证明有效，也不证明等价。

Source: comparison_cumulative10/aggregate_metrics.csv and paired_bootstrap_intervals.csv

## 8 Average learning efficiency does not improve

80 seconds

80 秒。该图是均值曲线，逐种子曲线在报告。AUC积分50k到1M，不补0点。K4平均AUC更低，首次80%也需同时说9/10达标，不单凭达标者平均下结论。

Source: course_delivery_20261104_evidence_v2/learning_curves.csv; comparison_cumulative10/aggregate_metrics.csv

## 9 Trajectories locate success and failure stages

70 seconds

70 秒。左两图K1成败，右两图K4成败。按固定排序选择。说明某次任务成功完成链条，失败在640步超时。动作轨迹描述失效阶段，不能单凭重复位置证明记忆不足。

Source: course_delivery_20261104_evidence_v2/cases.json; original seeds 0–2, final 8×8 trajectories

## 10 The recurrent variant has a stability bottleneck

65 seconds

65 秒。补充变体不是主比较。四个种子全验证零，但训练见过零星正奖励，所以不能说从未碰到奖励。容量和优化都变了，不能据此否定记忆。

Source: course_delivery_20261104_lstm/per_seed_metrics.csv; report/LSTM_RESULTS_20261103.md

## 11 The evidence chain has explicit boundaries

60 seconds

60 秒。说明16权重哈希与加载，16回合复放一致，只是抽样。对照新增七对依赖历史汇总，等待原始产物。52测试是工程验证而非学习证据。

Source: course_delivery_20261104_evidence_v2/inventory.json, replay_checks.json, provenance.json; local pytest

## 12 Temporal context gives no stable advantage here

30 seconds

30 秒。重申固定预算限定结论，不推广为记忆无用。主要贡献公平比较、重复性和失效分析。进入3分钟问答。

Source: comparison_cumulative10; course_delivery_20261104_lstm

## 13 Secondary metrics retain undefined outcomes

Backup

备份。成功步数取每种子中位数再平均，括号是有效种子数。阈值步数均值仅对达标种子，不代表整体学习速度。

Source: course_delivery_20261104_evidence_v2/all_metrics.csv

## 14 Questions about fairness and interpretation

Backup

备份用于3分钟问答。Q1为何不用best：预算终点避免选优。Q2是否更多回合解决：不能代替训练重复。Q3为何LSTM差：训练不稳定是描述，原因未隔离。Q4计时：CPU共享负载混杂。Q5 AI：Codex辅助代码审计写作，团队须核验并解释。

Source: Handbook §2 and §7; configs; audit records
