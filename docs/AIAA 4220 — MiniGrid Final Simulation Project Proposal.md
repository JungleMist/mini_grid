# AIAA 4220 — MiniGrid Final Simulation Project Proposal

## 1. 项目概述

**项目名称：** Improving Partially Observable Navigation in MiniGrid through Temporal Frame Stacking

**中文名称：** 基于时序帧堆叠的 MiniGrid 部分可观测导航策略优化

**研究方向：** Track 1 — MiniGrid: Sparse-Reward Navigation

**项目成员：** 2–3 人

**预计周期：** 3 周

### 1.1 项目背景

MiniGrid 是一个面向强化学习研究的轻量级网格仿真环境。本项目使用 DoorKey 任务：智能体需要在部分可观测的环境中寻找钥匙、拾取钥匙、解锁房门并到达目标位置。

该任务具有两个主要挑战：

- **稀疏奖励（Sparse Reward）：** 智能体只有到达终点后才能获得正奖励，导致有效探索比较困难。
- **部分可观测性（Partial Observability）：** 智能体只能观察当前位置附近的 7×7 局部区域，无法直接获取完整地图。

标准 PPO 使用当前观测生成动作，缺少显式的历史状态存储机制。

本项目研究：通过提供短时间窗口内的历史观测，是否能够改善智能体的学习效率、任务成功率与零样本泛化能力。

### 1.2 核心研究问题

**RQ1：** 引入历史观测信息是否能够提高 DoorKey-6x6 导航任务的成功率？

**RQ2：** 历史观测是否有助于提升 PPO 在稀疏奖励环境中的样本效率？

**RQ3：** 在 6×6 地图上训练的历史观测策略，是否能够在未经训练的 8×8 地图上实现更好的零样本迁移？

### 1.3 研究假设

H1：与单帧观测相比，使用最近 4 帧观测的 PPO 策略有机会获得更高的训练任务成功率。

H2：历史观测能够提供物体位置变化和智能体运动相关的时序线索，从而可能减少重复探索，提高学习效率。

H3：历史观测可能改善智能体在更大地图上的行为稳定性，但由于帧堆叠只能提供有限的短期记忆，不能保证其零样本泛化能力优于基线。

以上为待检验假设，不预设实验一定取得正向结果。

## 2. 技术方案

### 2.1 仿真环境

采用课程指定的环境与算法。

| 项目         | 配置                          |
| ------------ | ----------------------------- |
| 仿真平台     | MiniGrid 3.1.x                |
| 强化学习框架 | Gymnasium + Stable-Baselines3 |
| 训练环境     | MiniGrid-DoorKey-6x6-v0       |
| 泛化测试     | MiniGrid-DoorKey-8x8-v0       |
| 强化学习算法 | PPO                           |
| 特征提取网络 | 官方教程的自定义 CNN          |
| 观测模式     | 7×7 部分观测                  |
| 观测封装     | ImgObsWrapper                 |
| 训练预算     | 每种子 1,000,000 环境步       |
| 随机种子     | 3 个                          |
| 主要评价指标 | Episode Success Rate          |

### 2.2 Baseline：Single-Frame PPO

首先复现 MiniGrid 官方 Stable-Baselines3 教程提供的 PPO + 自定义 CNN 方案。

智能体在时间步 t 接收当前观测：

[
o_t \in \mathbb{R}^{7\times7\times3}
]

其中三个通道表示每个网格单元的物体类型、颜色和状态编码，而不是普通 RGB 像素。

经过 CNN 编码：

[
z_t=f_\theta(o_t)
]

再由 PPO 策略网络生成动作分布：

[
a_t\sim\pi_\theta(\cdot\mid z_t)
]

训练时直接使用 MiniGrid 的原始环境奖励，不进行额外的奖励塑形或探索奖励修改。

完整保留官方教程的特征提取器结构，并固定 PPO 的网络与训练超参数。

### 2.3 Improvement：Temporal Frame Stacking

主要改进为增加时间维度上的历史信息。

把最近 K 帧部分观测按照时间顺序堆叠：

[
\tilde{o}*t=
\operatorname{Concat}
(o*{t-K+1},\ldots,o_{t})
]

本项目设置：

[
K=4
]

因此，输入张量从单帧的：

[
7\times7\times3
]

扩展为：

[
7\times7\times12
]

按照实现约定，可以在 CNN 输入前转换为通道优先格式：

[
(C,H,W)=(12,7,7)
]

策略变为：

[
a_t\sim\pi_\theta(
\cdot\mid f_\theta(\tilde{o}_t))
]

实现时，CNN 的首层输入通道数需要适配新的观测维度。其余网络设计、PPO 配置、奖励函数与训练预算尽量保持不变。

这种方案的优点是：

1. 不需要替换原始 PPO 训练算法。
2. 可以直接沿用官方 CNN 特征提取器。
3. 不需要维护循环神经网络的隐状态。
4. 易于对比单帧和多帧的差异。

需要注意，Frame Stacking 是一种有限窗口历史信息机制，不能等同于完整的长期记忆模型。

## 3. 受控实验设计

### 3.1 实验组

设置两个主要实验组：

| 组别            | 策略                       | 历史帧数 | 训练步数/种子 |
| --------------- | -------------------------- | -------- | ------------- |
| A — Baseline    | CNN + PPO                  | 1        | 1,000,000     |
| B — Improvement | Frame Stacking + CNN + PPO | 4        | 1,000,000     |

两组使用相同的训练环境、奖励机制、PPO 超参数和随机种子。

帧堆叠带来的首层网络输入维度变化属于主要改进的必要结构变化，需要在报告中明确披露，并记录参数量差异。

### 3.2 随机种子

采用：

- Seed 0
- Seed 1
- Seed 2

每组分别训练三个独立模型。

总训练预算：

[
2\times3\times10^6
=6,000,000
]

即至少完成六次完整训练。

### 3.3 检查点和验证集

按照课程要求，每隔 50,000 环境步保存并评估一次模型：

[
50K,\ 100K,\ldots,\ 1000K
]

每次训练包含 20 个评估检查点。

建议在每个检查点采用固定的 100 个 6×6 验证回合。回合种子独立于训练随机种子，并在所有方法之间保持一致。

测试阶段采用：

- 6×6：每个训练种子评估 100 个固定回合。
- 8×8：每个训练种子评估 100 个固定回合。
- 所有评估采用确定性动作选择。
- 8×8 测试严格禁止额外训练或微调。

最终模型采用 1,000,000 步检查点，不根据测试集结果挑选最佳模型。

### 3.4 必须控制的变量

| 控制变量 | 具体要求                                   |
| -------- | ------------------------------------------ |
| 环境     | 同样的 DoorKey-6x6                         |
| 算法     | PPO                                        |
| 训练预算 | 每种子 100 万步                            |
| 随机性   | 对应相同训练种子                           |
| 网络     | 除输入通道外，保持相同结构                 |
| PPO 参数 | 学习率、batch size、GAE、clip range 等相同 |
| 奖励     | 原始环境奖励                               |
| 测试数据 | 完全相同的评估回合列表                     |
| 评估代码 | 使用同一评价函数                           |
| 硬件环境 | 尽可能保持一致，记录具体设备               |

特别注意：

- 帧堆叠不能跨越两个独立 Episode。
- 每次环境重置都必须正确重置历史帧。
- 训练和评估时必须采用一致的观测封装。
- 环境步数以实际交互步数计，不将 PPO 更新次数当作环境步数。
- 确保 6×6 和 8×8 模型具有一致的观测空间定义。

## 4. 实现与代码结构

### 4.1 技术组件

- Python
- PyTorch
- MiniGrid
- Gymnasium
- Stable-Baselines3
- NumPy / Pandas
- Matplotlib
- TensorBoard

建议使用 Stable-Baselines3 的 `VecFrameStack` 实现历史观测堆叠。

推荐先把原始观测转换为通道优先格式，再在通道维度堆叠。这样可以避免帧堆叠后因输入形状变化导致通道顺序被错误推断。

### 4.2 推荐项目目录

```
minigrid-project/
├── configs/
│   ├── baseline.yaml
│   └── frame_stack.yaml
├── src/
│   ├── environments.py
│   ├── feature_extractor.py
│   ├── train_minigrid.py
│   ├── evaluate.py
│   ├── metrics.py
│   └── visualize.py
├── scripts/
│   ├── run_baseline.sh
│   ├── run_improved.sh
│   └── run_evaluation.sh
├── results/
│   ├── baseline/
│   ├── improved/
│   └── figures/
├── checkpoints/
├── videos/
├── report/
├── slides/
├── requirements.txt
└── README.md
```

### 4.3 训练接口

以课程示例命令为基础，统一实现以下训练接口：

**Baseline：**

```
python src/train_minigrid.py --env-id MiniGrid-DoorKey-6x6-v0 --algo ppo --total-steps 1000000 --seed 0 --frame-stack 1
```

**Improvement：**

```
python src/train_minigrid.py --env-id MiniGrid-DoorKey-6x6-v0 --algo ppo --total-steps 1000000 --seed 0 --frame-stack 4
```

以上是计划开发的脚本接口，不是 MiniGrid 已经提供的现成命令。

脚本应支持自动保存：

- 每个训练检查点
- PPO 训练日志
- 每次验证的 Success Rate
- 环境交互步数
- 训练耗时
- 训练配置和随机种子

## 5. 评估指标与结果分析

### 5.1 主要评价指标

**Episode Success Rate**

[
SR=\frac{1}{N}\sum_{i=1}^{N}s_i
]

其中：

[
s_i=
\begin{cases}
1,&\text{成功到达目标}\
0,&\text{其他情况}
\end{cases}
]

分别计算：

- SR-6×6：原任务成功率。
- SR-8×8：零样本迁移成功率。

以两组策略的平均成功率差值衡量性能变化：

[
\Delta SR=
SR_{\mathrm{stack}}-SR_{\mathrm{baseline}}
]

### 5.2 辅助评价指标

| 指标                    | 作用                           |
| ----------------------- | ------------------------------ |
| Mean Return             | 衡量整体累计奖励               |
| Median Successful Steps | 衡量成功任务的完成效率         |
| Training AUC            | 衡量训练过程中的整体学习表现   |
| Steps to 80% Success    | 衡量达到目标成功率所需训练步数 |
| Wall-clock Time         | 衡量额外计算开销               |
| SR-8×8                  | 衡量跨地图尺寸的零样本泛化     |

其中 Training AUC 使用训练步数与 Success Rate 学习曲线计算，所有方法采用相同横坐标范围。

Steps to 80% Success 定义为：首次在规定评估检查点达到至少 80% 成功率的环境交互步数。若未达到阈值，报告为未达到，不进行外推。

### 5.3 统计分析

每个模型报告三个训练种子的独立结果。

建议使用：

- Mean ± Standard Deviation
- 每个种子的原始结果
- 配对种子下的性能差值
- 适当的置信区间与不确定性说明

由于只有 3 个独立训练种子，不应仅依赖单一显著性检验或把同一模型内的全部 Episode 视为独立训练重复。

### 5.4 可视化结果

计划制作：

**Figure 1 — Training Learning Curves**

- 横轴：Environment Steps
- 纵轴：6×6 Success Rate
- 展示 Baseline 和 Improved
- 加入跨种子的变异范围

**Figure 2 — Final Success Rate Comparison**

- 6×6 Baseline vs. Improved
- 8×8 Baseline vs. Improved
- 展示三个种子的独立结果与统计不确定性

**Figure 3 — Sample Efficiency**

- Success Rate 随训练步数变化
- 标示 80% 成功率阈值
- 比较两组达到阈值的训练步数

**Table 1 — Quantitative Comparison**

汇总成功率、平均回报、训练 AUC、完成步数和训练时间。

**Figure 4 — Representative Trajectories**

展示至少两个成功和两个失败的典型导航轨迹，并解释其原因。

### 5.5 失败案例分析

重点检查：

1. 智能体是否能够正确接近并拾取钥匙。
2. 拾取钥匙后是否能够找到并解锁房门。
3. 是否在局部区域内反复移动或转向。
4. 是否在接近目标后仍然无法完成任务。
5. 8×8 地图上的失败是否与局部视野和短期记忆限制有关。

可以额外将执行过程分解为：

寻找钥匙 → 拾取钥匙 → 解锁房门 → 到达目标。

分析 Frame Stacking 对不同阶段的行为影响，而不只关注最终成功率。

## 6. 项目执行计划

建议分为五个阶段，累计约 21 天。

| 阶段                      | 时间      | 工作内容                               | 验收产物                  |
| ------------------------- | --------- | -------------------------------------- | ------------------------- |
| 1. 环境与基线验证         | Day 1–4   | 环境部署、官方代码适配、少量训练测试   | Baseline 可运行，配置冻结 |
| 2. Baseline 正式训练      | Day 5–8   | 三种子训练、保存检查点和日志           | 完整 Baseline 实验结果    |
| 3. Improvement 实现与训练 | Day 9–14  | Frame Stacking、正确性测试、三种子训练 | 完整 Improved 实验结果    |
| 4. 评估与分析             | Day 15–18 | 6×6/8×8 测试、统计分析、轨迹可视化     | 指标表、曲线和案例        |
| 5. 汇报与交付             | Day 19–21 | 整理代码、报告、PPT 和演示视频         | 全部提交材料              |

以上安排以能够正常运行训练环境为前提。如果部署或训练时间超出预期，应首先保障规定的 Baseline、三个种子和主要对照实验，不优先开展额外消融。

## 7. 团队分工

建议采用三人分工。

| 成员     | 主要负责                  | 具体任务                                      |
| -------- | ------------------------- | --------------------------------------------- |
| Member A | Baseline & Infrastructure | 环境部署、官方 Baseline、训练流水线、版本控制 |
| Member B | Model Improvement         | Frame Stacking、CNN 输入适配、改进模型训练    |
| Member C | Evaluation & Reporting    | 评估脚本、统计分析、可视化、报告与视频        |

协作要求：

- A、B 共同检查训练预算和实验配置的一致性。
- B、C 共同检查模型输入与评估代码。
- A、C 共同审核结果的可复现性。
- 所有成员参与论文式结论讨论与最终展示。
- 所有成员均需理解整体训练、评估和改进机制。

若只有两名成员，则将评估、可视化和报告任务均分。

## 8. 潜在风险与应对策略

| 风险                      | 影响                 | 应对策略                               |
| ------------------------- | -------------------- | -------------------------------------- |
| Baseline 学习不稳定       | 难以进行有效比较     | 先核查官方网络、PPO 参数及环境封装     |
| Frame Stacking 效果有限   | 成功率没有改善       | 保留负面结果，分析短期记忆机制的局限   |
| 6×6 Baseline 性能接近饱和 | 难以观察提升         | 重点分析样本效率与 8×8 零样本成功率    |
| 历史帧处理错误            | 训练与评估失真       | 测试 reset 行为、堆叠顺序和通道形状    |
| 随机种子结果差异较大      | 结论不稳定           | 完整报告三个种子及配对差异             |
| 软件版本不兼容            | 无法复现或运行       | 固定版本和代码提交，记录安装环境与错误 |
| 时间预算不足              | 无法完成所有扩展实验 | 优先完成规定主实验，取消可选扩展       |

### 8.1 可选扩展实验

如果主要实验提前完成，可以增加 K=2 的帧堆叠实验，分析记忆窗口长度与模型效果之间的关系。

这一实验应明确作为 Ablation Study，不改变 K=1 与 K=4 的主要研究对比，并遵守相同训练预算与种子要求。

## 9. 最终交付物

1. 完整 Baseline 和 Improvement 代码。
2. 锁定的软件依赖、环境配置与训练参数。
3. 六次主要训练实验的日志与最终模型。
4. 全部逐回合原始评估数据。
5. 三种子学习曲线、性能对比与不确定性分析。
6. 至少两个成功和两个失败的导航轨迹。
7. 30–60 秒的预录制演示视频。
8. 不超过 6 页正文的书面报告（不含参考文献及规定附录）。
9. 最终展示 PPTX 和 PDF。
10. README、成员贡献说明和生成式 AI 使用声明。

### 验收标准

项目完成的最低判定标准不是 Improved 的成功率必须高于 Baseline，而是：

- 完成两个模型的三个种子训练。
- 满足 100 万步/种子的固定训练预算。
- 完成指定 6×6 和 8×8 评估。
- 提供所有必需的指标、图表及轨迹。
- 保证实验对比公平且可复现。
- 对实验中的成功和失败给出技术解释。

## 10. 预期研究贡献

本项目预计形成三个方面的实验结论。

**第一，短期时序信息的作用。** 通过对比单帧 PPO 与四帧 PPO，分析局部历史信息在部分可观测导航任务中的实际作用。

**第二，学习效率与最终性能的关系。** 通过学习曲线、训练 AUC 和达到指定成功率的步数，区分收敛速度与最终策略能力。

**第三，历史观测与零样本泛化的关系。** 研究相同策略在更大地图上的表现，分析有限记忆窗口能否缓解部分可观测性，以及其局限性。

项目最终将提供完整训练代码、受控实验、可视化分析与可复现的结果报告。

## References

1. AIAA 4220, *Final Simulation Project Handbook*, Track 1: MiniGrid — Sparse-Reward Navigation, Fall 2026.
2. MiniGrid DoorKey Environment: https://minigrid.farama.org/main/environments/minigrid/DoorKeyEnv/
3. MiniGrid Official PPO Training Tutorial: https://minigrid.farama.org/content/training/
4. Stable-Baselines3 Vectorized Environments: https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html
5. MiniGrid GitHub Repository: https://github.com/Farama-Foundation/Minigrid