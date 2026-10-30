# MiniGrid — Single-Frame PPO Baseline

根据 [项目 proposal](docs/AIAA%204220%20%E2%80%94%20MiniGrid%20Final%20Simulation%20Project%20Proposal.md) 实现的 AIAA 4220 baseline。
当前交付是训练、验证、独立测试和学习曲线流水线；短程测试只验证工程正确性，不代表学习成功。三种子各 100 万步的正式实验需单独运行。

## 目录与技术栈

```text
configs/             baseline.yaml / frame_stack.yaml（只在实验名称和 K 上不同）
src/                 environments.py / feature_extractor.py / train_minigrid.py
                     evaluate.py / metrics.py / visualize.py / experiment.py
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

K=4 的公共封装已预留，并测试了 `(12,7,7)` 输入、从旧到新的通道顺序及 episode reset 的零填充。其余特征提取结构和参数相同，首层额外 **576** 个参数（16×9×2×2）。`configs/frame_stack.yaml` 和 `scripts/run_improved.sh` 为后续阶段提供相同接口，本轮不开展改进模型正式训练。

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
- `summary.json`、`status.json`：本次运行摘要及 complete/failed 状态。
- `config.yaml`、`runtime.json`、`evaluation_seeds.json`、`environment.freeze.txt`、`source/`、`source_hashes.json`：配置、设备、参数量、软件版本和源码快照。
- `test/<模型名>/`：两个地图各自的原始回合 CSV、汇总与可选轨迹 JSON。轨迹包含动作前位置、方向和动作，供后续失败分析；不向策略提供这些诊断信息。

`train_seconds` 包括训练交互及更新，`evaluation_seconds` 单独记录验证，`wall_clock_seconds` 包括模型初始化、保存和验证等；依赖安装与训练前文件归档不计入该运行时间。

## 指标与绘图

```bash
python src/visualize.py --run-dirs results/baseline/seed_0 \
  results/baseline/seed_1 results/baseline/seed_2
tensorboard --logdir results/baseline
```

输出学习曲线 PNG/PDF、曲线原始表以及每种子的验证指标表。均值和样本标准差以独立训练种子为单位；单种子不绘制标准差带。三种子都未完成时不能当作完整 baseline 实验。

Training AUC 使用梯形积分，统一正式检查点范围 **50K–1000K**，不虚构 0 步成功率；同时报告积分区间与归一化 AUC（除以区间长度）。比较两组时必须使用相同完整区间。Steps to 80% 为首个验证成功率 ≥0.8 的规定检查点，未达到用 JSON `null` / CSV 空值表示，不外推。没有成功回合时成功步数中位数同样为空。

后续正式结果需要补齐跨种子最终测试对比表/图、成败案例轨迹图、演示视频、报告和幻灯片；本轮不会生成假实验数据或宣称 H1–H3 已得到验证。只有三个独立训练种子，应报告每个种子与配对差值，不能把同一模型的 100 回合当成 100 个独立训练重复。

## 来源

- [MiniGrid 官方训练教程（CNN 与 policy kwargs）](https://minigrid.farama.org/content/training/)
- [DoorKey 官方任务、符号观测与奖励定义](https://minigrid.farama.org/main/environments/minigrid/DoorKeyEnv/)
- [Stable-Baselines3 2.7.0 PPO API](https://stable-baselines3.readthedocs.io/en/v2.7.0/modules/ppo.html)
- [Stable-Baselines3 2.7.0 VecEnv 与 VecFrameStack](https://stable-baselines3.readthedocs.io/en/v2.7.0/guide/vec_envs.html)

本轮 baseline 代码与文档由 Codex 辅助实现；最终成员贡献和 AI 使用声明需由团队按实际工作补全。
