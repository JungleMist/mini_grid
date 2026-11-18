# MiniGrid — Single-Frame / Four-Frame PPO

根据 [项目 proposal](docs/AIAA%204220%20%E2%80%94%20MiniGrid%20Final%20Simulation%20Project%20Proposal.md) 实现的 AIAA 4220 baseline 与 K=4 improvement。
提供训练、验证、独立测试、配对比较及轨迹诊断流水线；短程测试只验证工程正确性，不代表学习成功。正式实验需单独运行，改进效果属于待检验假设。

## 目录与技术栈

```text
configs/             baseline.yaml / frame_stack.yaml（只在实验名称和 K 上不同）
src/                 environments.py / feature_extractor.py / train_minigrid.py
                     evaluate.py / compare.py / trajectories.py / metrics.py / visualize.py / experiment.py
scripts/             run_baseline.sh / run_improved.sh / run_evaluation.sh
results/             baseline/ / improved/ / figures/
checkpoints/         <实验组>/<运行名称>/
videos/              预留演示视频
report/              验证记录及报告
slides/              预留展示材料
tests/               观测、重置、奖励、预算和训练/加载集成测试
docs/                原始 proposal
requirements.txt     直接依赖的精确版本
```

Python 3.11 + PyTorch、MiniGrid **3.1.0**、Gymnasium、Stable-Baselines3、NumPy、Pandas、Matplotlib、TensorBoard；另用 PyYAML 读取配置。默认 CPU、单环境、单 PyTorch 线程，便于小型 CNN 的可复现运行。每次运行保存实际平台和所有安装包版本；不同硬件仍可能存在数值差异。

## 安装与快速检查

```bash
# 使用 Python 3.11；macOS 自带的 Python 3.9 无法安装 MiniGrid 3.1.0。
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

若使用 uv：`uv venv --python 3.11 .venv`，再 `uv pip install --python .venv/bin/python -r requirements.txt`。
直接依赖已经固定；每次运行的 `environment.freeze.txt` 和 `runtime.json` 记录完整的实际依赖集合。正式实验应使用同一环境；跨平台安装时须重新核对 PyTorch 和驱动。
`requirements-macos-arm64.lock.txt` 记录本次本机验证安装的全部精确依赖，可在 Python 3.11 / macOS ARM64 上用 `-r` 安装。它不是跨平台的 CUDA 锁文件。

完整命令行短程检查（约束仍要求步数可整除 rollout 和验证间隔）：

```bash
python src/train_minigrid.py --total-steps 128 --n-steps 32 --batch-size 16 \
  --eval-interval 64 --eval-episodes 2 --run-name smoke_seed_0
python src/evaluate.py --model checkpoints/baseline/smoke_seed_0/final.zip \
  --run-dir results/baseline/smoke_seed_0 --episodes 2 --trajectories
python src/visualize.py --run-dirs results/baseline/smoke_seed_0 \
  --output-dir results/figures/smoke
```

短程命令必须使用独立运行名称。目录已存在会立即报错，防止混入旧结果；重新检查时更换名称。

## 正式 baseline

接口与 proposal 一致，以下单种子命令默认读取 `configs/baseline.yaml`：

```bash
python src/train_minigrid.py --env-id MiniGrid-DoorKey-6x6-v0 --algo ppo \
  --total-steps 1000000 --seed 0 --frame-stack 1
```

三个种子顺序运行：

```bash
bash scripts/run_baseline.sh
```

这会使用 `.venv/bin/python`。可设置 `PYTHON_BIN=/absolute/path/to/python` 指定已安装相同依赖的解释器。
正式运行名称默认为 `seed_0`、`seed_1`、`seed_2`。不自动恢复中断训练，因为 PPO 模型文件不包含完全可重放的环境与优化中间状态；中断记录保留为失败状态，应另命名后完整重跑。

### 网络与参数冻结

输入链：原始 7×7 局部字典观测 → `ImgObsWrapper` → `Monitor` → `DummyVecEnv` → `VecTransposeImage` → `(3,7,7)`。
物体/颜色/状态符号值直接输入网络，**不除以 255**；不使用 RGB、全局地图、方向或 mission 作为额外输入，不做奖励塑形或奖励归一化。

CNN 按 [MiniGrid 官方训练教程](https://minigrid.farama.org/content/training/)：
三层 2×2、stride 1 卷积（16、32、64 通道），每层 ReLU；Flatten → Linear(1024,128) → ReLU。
策略和值函数各用 `[64,64]` 的默认 Tanh MLP；默认正交初始化。官方教程使用 Empty-16x16，本项目适配到 DoorKey，尚不能保证给定预算下收敛。

PPO 参数全部写在 YAML：学习率 0.0003，`n_steps=2000`，`batch_size=100`，10 epochs，γ=0.99，GAE λ=0.95，clip=0.2，entropy coefficient=0，value coefficient=0.5，最大梯度范数 0.5，标准化 advantage，无 value clipping、target KL 或 SDE。

其中 rollout 长度和 minibatch 大小是**项目实现选择**，而非官方教程原始默认值 2048/64。这样每 50,000 步恰好包含 25 个 rollout，100 万步恰好包含 500 个 rollout。配置不满足整除条件会拒绝运行，避免 SB3 `total_timesteps` 作为下界产生超预算。每个 50K 区段完成 PPO 更新后保存并验证；学习率与 clip 都是常数，分段 `learn` 不改变它们的时间调度。

K=4 使用 `(12,7,7)` 输入、从旧到新的通道顺序及 episode reset 的零填充。其余特征提取结构和参数相同，首层额外 **576** 个参数（16×9×2×2）；特征提取器参数从 141,744 增至 142,320，完整策略从 167,096 增至 167,672。运行元数据记录实际参数量与增量。CLI 根据生效的 K 统一名称为 baseline / ablation_k2 / improved；直接调用 `train()` 时，配置名称与 K 不一致会报错。

## K=4 改进实验

先做独立命名的短程 smoke（重复运行须更换名称）：

```bash
python src/train_minigrid.py --config configs/frame_stack.yaml --seed 0 \
  --total-steps 128 --n-steps 32 --batch-size 16 \
  --eval-interval 64 --eval-episodes 2 --run-name smoke_k4_seed_0
python src/evaluate.py --model checkpoints/improved/smoke_k4_seed_0/final.zip \
  --run-dir results/improved/smoke_k4_seed_0 --trajectories
python src/visualize.py \
  --trajectory-files results/improved/smoke_k4_seed_0/test/final/*_trajectories.json \
  --output-dir results/figures/smoke_k4
```

下面是**需要另行启动**的正式训练与测试，不是 smoke：

```bash
# 单种子；也可沿用 proposal 的 --frame-stack 4 接口。
python src/train_minigrid.py --config configs/frame_stack.yaml --seed 0
# 三种子顺序训练；与上面的单种子命令二选一，不能重复使用 seed_0 目录。
bash scripts/run_improved.sh
bash scripts/run_evaluation.sh improved
```

保持与 baseline 相同的 CPU、线程数、依赖版本、PPO 参数及评估列表，不因为看到 baseline 结果就调整主实验。正式 improved 不能以 smoke 权重继续训练。

## 检查点验证与最终测试

每 50K 保存一次，共 20 个检查点；在 **6×6** 上确定性验证，固定 seeds **10000–10099**，每个检查点重新使用同一列表。
训练和验证是两个独立环境，验证过程保留 Python/NumPy/PyTorch 训练 RNG 状态；验证交互不计入训练预算。
原始任务的回合上限是 6×6 的 360 步与 8×8 的 640 步（`10 * size²`），本项目保留该差异并在评估摘要中记录。每个正式训练种子的 20×100 次验证最多还需 720,000 次环境交互，需单独预留评估耗时。

训练种子是 0、1、2。最终测试固定 seeds **20000–20099**，每个模型分别在 6×6 和 8×8 上各测 100 回合。种子列表存入运行目录。回合种子互斥不保证布局互斥：有限地图空间可能重复，不能宣称这是严格未见布局测试。

```bash
# 对三个已完成 baseline 的 final.zip 评估；两个地图自动使用相同观测封装。
bash scripts/run_evaluation.sh baseline

# 或单模型评估；默认测试两个地图、各 100 回合。
python src/evaluate.py --model checkpoints/baseline/seed_0/final.zip \
  --run-dir results/baseline/seed_0 --trajectories
```

评估脚本只加载和预测，不调用训练；8×8 不微调。最终结果必须来自 `final.zip`（预算终点），不按验证或测试成功率挑选模型。也允许手动评估中间检查点作诊断，输出会记录实际训练步数和模型 SHA256，不能将其冒充最终结果。已存在的评估目录也拒绝覆盖。

成功定义为 DoorKey 原始环境在目标处终止并给出正奖励；超时失败。保留 Gymnasium 原始 terminated/truncated 标志，包含到达目标恰好发生在时间上限的情况。成功率与平均回报分别计算，不将带时间折扣的环境回报当作成功率。

### 运行产物

- `checkpoints/<组>/<名称>/ppo_0050000_steps.zip` 等，以及预算终点 `final.zip`。
- `results/<组>/<名称>/train.monitor.csv`：训练回合原始回报、长度和成功标志。
- `logs/progress.csv`、TensorBoard event：PPO 训练损失和验证指标；日志字段稀疏行是独立 dump 的正常行为。
- `validation.csv`：检查点成功率、回报、成功步数中位数及累计训练/验证/经过时间。
- `validation_*_episodes.csv`：每次验证的逐回合种子、成功、回报、步数和终止标志。
- `summary.json`、`status.json`：本次运行摘要及 complete/failed 状态；新运行的摘要包含终点模型 SHA256。
- `config.yaml`、`runtime.json`、`evaluation_seeds.json`、`environment.freeze.txt`、`source/`、`source_hashes.json`：配置、设备、参数量、软件版本和源码快照。
- `test/<模型名>/`：两个地图各自的原始回合 CSV、汇总与可选轨迹 JSON。新轨迹保留逐回合列表和原有动作前位置、方向、动作字段，增加 `trajectory_schema_version: 2`、`initial_grid`（x/y/channel 轴）、`initial_state`、每步 `state_after` 和 `events`。事件为 `picked_key` / `unlocked_door` / `opened_door` / `reached_goal`，仅在状态发生相应变化时记录。终止状态在自动 reset 前采集。
- 诊断启用时，逐回合 CSV 额外记录 `last_completed_stage` 和 `repeated_state_visits`。后者为动作前及最终位置/方向序列中的重复访问总数，不等同于已确认的循环或失败原因。完整地图、携带物和门状态不进入策略输入，也不修改奖励；普通训练与验证默认关闭诊断。

`train_seconds` 包括训练交互及更新，`evaluation_seconds` 单独记录验证，`wall_clock_seconds` 包括模型初始化、保存和验证等；依赖安装与训练前文件归档不计入该运行时间。

## 指标与绘图

```bash
python src/visualize.py --run-dirs results/baseline/seed_0 \
  results/baseline/seed_1 results/baseline/seed_2
tensorboard --logdir results/baseline
```

输出学习曲线 PNG/PDF、曲线原始表以及每种子的验证指标表。均值和样本标准差以独立训练种子为单位；单种子不绘制标准差带。三种子都未完成时不能当作完整 baseline 实验。

Training AUC 使用梯形积分，统一正式检查点范围 **50K–1000K**，不虚构 0 步成功率；同时报告积分区间与归一化 AUC（除以区间长度）。比较两组时必须使用相同完整区间。Steps to 80% 为首个验证成功率 ≥0.8 的规定检查点，未达到用 JSON `null` / CSV 空值表示，不外推。没有成功回合时成功步数中位数同样为空。

## Baseline / Improved 配对比较

两组三种子正式训练与最终测试完成后执行：

```bash
python src/compare.py --baseline-dir results/baseline \
  --improved-dir results/improved \
  --output-dir results/analysis/baseline_vs_improved
# 若只有完整训练与验证记录，可明确仅分析验证；不生成最终测试结论。
python src/compare.py --validation-only \
  --output-dir results/analysis/baseline_vs_improved_validation
```

比较入口默认接受两组 seeds 0/1/2，可用 `--training-seeds 0 1 2 3 4 5` 显式指定扩展后的完整配对种子列表；每种子仍要求 1M 步和完整 20 个 50K 检查点。不同批次配置可列出不同的可用训练种子，但当前种子必须在各自列表中，其余控制变量仍需一致。默认要求 `test/final` 下两个尺寸各 100 个指定回合的 CSV 和摘要。会核对配置控制变量、训练依赖版本、原始回合、原始奖励/终止标志、学习曲线、AUC、汇总与模型元数据。缺项或不一致立即报错，输出目录已存在也拒绝覆盖，不会自动挑选得分更高的模型。

新运行用训练/测试摘要中的模型 SHA256 绑定终点权重；权重在本地时另行核对实际文件哈希。旧运行缺少训练模型哈希且权重不在本地时，审计明确记录绑定未经核验；日志核对不能替代权重推理复现。记录设备和平台差异，不把不同硬件上的耗时差异直接解释为堆叠开销。即便元数据相同，也不能保证机器负载等条件完全一致。

输出文件：

- `per_seed_metrics.csv`：逐种子验证与最终测试指标；`learning_curves.csv`：绘图原始曲线。
- `aggregate_metrics.csv`：各指标跨训练种子的均值、样本 SD、有效数量。
- `paired_differences.csv` / `paired_summary.csv`：逐种子 improved − baseline 差值及差值均值/SD。阈值未达到时不填预算上限，不为缺失项计算差值。
- `summary.json` / `audit.json`：模式标记、统计摘要、输入 SHA256、运行环境、缺失诊断和补采命令。
- `learning_curves` / `steps_to_80_percent` / `final_success_rates` 的 PNG/PDF；validation-only 模式不输出最终成功率图。
- `trajectories_<方法>_<尺寸>.png/.pdf`：每个方法/尺寸按训练种子、回合种子升序选择最多两个成功和两个失败，保留缺少案例的空位说明。地图显示初始物体，路径包含动作后终点，标记阶段事件；案例清单保存在审计 JSON 中。

旧轨迹没有完整地图或阶段信息仍可参与量化比较；审计会注明无法绘制案例。可用 `evaluate.py --trajectories --output-dir <新的目录>` 补采，保持现有证据不被覆盖；核对模型哈希和回合列表后再归档为正式 `test/final` 输入。不要直接覆盖原测试目录。

历史进展（2026-11-01）保留在执行记录中。当前（2026-11-04）已收到 K=1/K=4 十种子历史汇总以及 LSTM 十种子原始结果与 final.zip；本地重新审计的对照原始记录仍为两组各 seed 0–2。新增 seed 3–9 的原始目录及权重尚待定位。应报告每个种子与配对差值，不能把同一模型的 100 回合当成 100 个独立训练重复，也不能预设 H1–H3 成立。

## 扩展训练与独立开发集诊断

`configs/extension_baseline.yaml` 与 `configs/extension_improved.yaml` 只将可用训练种子扩为 0–9，其他参数沿用正式实验。`scripts/run_extension.py` 必须从一个全新的独立项目快照执行，使用 `--legacy-root <原项目根目录>` 引用历史证据。它会拒绝已存在的 results/checkpoints/logs 目录；不会恢复部分训练或覆盖历史运行。

队列先为历史六个模型采集开发诊断，然后以两个 CPU 子进程并行训练种子 3–5，生成阶段比较后继续 6–9。每次训练后自动运行原协议 final 测试和开发诊断。历史种子、新增种子、累计种子分别汇总；配对不确定性使用训练种子为单位的百分位 bootstrap，小样本区间需谨慎解释。某次任务失败会保留日志并让该阶段其他任务完成，随后停止进入下一阶段。

开发地图种子固定为 30000–30199，每个模型在 6×6、8×8 各评估 200 回合；40000–40499 仅预留，不由此队列评估。开发种子与原验证和测试种子不重叠，但不保证生成的布局绝不重复。开发集结果不可当成未观察的最终测试结果。

单模型诊断示例（输出路径必须全新）：

```bash
python src/diagnose.py --model checkpoints/baseline/seed_0/final.zip \
  --run-dir results/baseline/seed_0 \
  --output-dir results/development/baseline/seed_0
```

输出逐回合阶段指标、拾钥匙/开门/过门/到达终点的条件成功率、位置与曼哈顿距离分层、无状态变化动作比例、完整环境状态重复访问次数及有界轨迹案例。特权状态只用于离线诊断，不进入策略输入。完整环境状态重复不包含堆帧历史，不能独自证明策略死循环；曼哈顿距离也不是可行最短路径。

当前部署位置、任务状态与复核方法见 `report/EXTENSION_EXECUTION_20261101.md`。

## LSTM 方法（本地实现，完整训练需手动启动）

新增单帧 CNN + LSTM 的 Recurrent PPO，配置见 `configs/lstm.yaml`，本地运行与三方法比较见 [LSTM 实验说明](docs/LSTM_EXPERIMENT.md)。沿用十个训练种子、1M 步预算、原生奖励和评估种子；新增循环参数、耗时及依赖会记录进运行证据。

```bash
uv pip install --python .venv/bin/python -r requirements-lstm.txt
bash scripts/run_lstm.sh
```

LSTM 十种子结果及 final.zip 已回传并通过本地记录与模型哈希核验；当前状态见下方课程交付入口。LSTM 的性能优劣用于比较方法有效性，不能单独证明长期记忆是否必要。

## 来源

- [MiniGrid 官方训练教程（CNN 与 policy kwargs）](https://minigrid.farama.org/content/training/)
- [DoorKey 官方任务、符号观测与奖励定义](https://minigrid.farama.org/main/environments/minigrid/DoorKeyEnv/)
- [Stable-Baselines3 2.7.0 PPO API](https://stable-baselines3.readthedocs.io/en/v2.7.0/modules/ppo.html)
- [Stable-Baselines3 2.7.0 VecEnv 与 VecFrameStack](https://stable-baselines3.readthedocs.io/en/v2.7.0/guide/vec_envs.html)

Baseline / improvement 代码与文档由 Codex 辅助实现；最终成员贡献和 AI 使用声明需由团队按实际工作补全。

## 2026 年 11 月 4 日课程交付

当前入口为 `delivery/20261104/README.md`。报告正文 6 页，参考文献及一页贡献/AI 附录另列；PPT 为 12 页主讲加 2 页备用，主讲预算合计 720 秒，问答另留 180 秒。视频按用户要求暂缓。课程模板/rubric、成员贡献与真实彩排仍需团队补充，材料尚不是完全可提交的终稿。

本轮本地验证：52 tests passed；16 个 final 权重与测试记录 SHA256 一致且可加载，抽样 16 个回合重放一致。K=1/K=4 新增 seed 3–9 沿用已归档历史汇总，不声称已重新审计这些原始记录。需要补充运行产物时在聊天告知用户，不自行连接服务器。

复算与重新生成（所有结果目录必须使用新名称）：

```bash
# 重审三种子原始对照
.venv/bin/python src/compare.py --baseline-dir results/baseline \
  --improved-dir results/improved --output-dir results/analysis/course_primary3_NEW
# 重审十种子 LSTM，实际读取本地权重
.venv/bin/python src/compare_lstm.py \
  --reference-dir results/analysis/paired_extension_20261101/comparison_cumulative10 \
  --output-dir results/analysis/course_lstm_NEW
# 从本轮冻结数据重建主表、学习曲线和四条轨迹，同时核验权重与抽样重放
MPLCONFIGDIR=/private/tmp/minigrid-mpl .venv/bin/python scripts/build_course_evidence.py \
  --output-dir results/analysis/course_figures_NEW
```

`build_course_evidence.py` 使用本轮冻结的 `course_delivery_20261104_lstm` 逐种子表和历史十种子对照，输入路径和哈希记在产物中。使用报告中完整三组数据需同时保留这些分析目录。报告制作脚本为 `scripts/build_course_report.py`，依赖 python-docx；PPT 制作脚本为 `scripts/course_deck/build_deck.mjs`，依赖 Codex bundled Artifact Tool。文档制作环境与训练环境分开，具体步骤见交付 README。
