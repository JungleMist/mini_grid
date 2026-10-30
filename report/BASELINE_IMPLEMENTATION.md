# Baseline implementation verification — 2026-10-25

实现范围：proposal 第 6 节阶段 1 的环境与 baseline 流水线；未执行三个种子的 100 万步正式实验，未检验研究假设。

## 配置和依据

- Python 3.11.15、MiniGrid 3.1.0、Gymnasium 1.2.0、Stable-Baselines3 2.7.0、PyTorch 2.7.1；本次验证设备 CPU / macOS ARM64。完整依赖见根目录 `requirements-macos-arm64.lock.txt`。
- 采用官方 MiniGrid 教程的三层 2×2 CNN，特征维度 128，不把符号观测除以 255。官方教程是 Empty 任务示例，本项目是 DoorKey 适配，不保证在给定预算内学会任务。
- Baseline 观测 `(3,7,7)`；特征提取器 141,744 个参数，完整策略 167,096 个参数。K=4 只使第一层增加 576 个参数，尚未开展其正式实验。
- `configs/baseline.yaml` 冻结正式参数；rollout 2000 / minibatch 100 是为了精确满足 50K 间隔和 1M 预算的项目选择，区别于 SB3 默认 2048 / 64。

## 自动验证

执行：`MPLCONFIGDIR=/private/tmp/minigrid-mpl .venv/bin/python -m pytest -q`

结果：**11 passed, 14 warnings in 52.95s**。警告来自 Matplotlib 3.10.3 对 Pyparsing 弃用接口的调用；没有失败项。

覆盖内容：

1. 6×6 / 8×8 的 K=1、K=4 观测空间，以及与原始观测和奖励的一致性。
2. 帧堆叠从旧到新的顺序、显式 reset / 自动 reset 历史清理、terminal observation 的正确历史。
3. 目标到达与纯超时的区分，包括成功与时间上限同一步发生。
4. CNN 输入/输出和参数量差异；两组正式配置只在组名和 K 上不同。
5. 不能精确满足 rollout/验证/预算整除条件的配置被拒绝；评估种子分离。
6. AUC、未达 80% 阈值、没有成功回合的空值处理。
7. 验证保留训练的 Python、NumPy、PyTorch RNG 状态。
8. 真实 DoorKey 的 32 步训练集成测试：16/32 步检查点、模型加载、6×6/8×8 重复确定性评估、已有运行目录保护。

额外通过了 Python 语法与三个 shell 脚本的 `bash -n` 检查。

## 命令行端到端检查

已实际执行 README 的短程训练、最终测试和绘图命令：

```bash
.venv/bin/python src/train_minigrid.py --total-steps 128 --n-steps 32 --batch-size 16 \
  --eval-interval 64 --eval-episodes 2 --run-name smoke_seed_0
.venv/bin/python src/evaluate.py --model checkpoints/baseline/smoke_seed_0/final.zip \
  --run-dir results/baseline/smoke_seed_0 --episodes 2 --trajectories
.venv/bin/python src/visualize.py --run-dirs results/baseline/smoke_seed_0 \
  --output-dir results/figures/smoke
```

实际训练步数：**128**。检查点：64、128，另存预算终点 `final.zip`。正式 baseline 配置未被烟雾测试覆盖修改。

验证种子 10000、10001；最终检查种子 20000、20001。两个地图各自最终检查 2 回合，均为 0 次成功；这是极短程的工程检查，不能用来评价 baseline 性能或研究假设。回合上限保留原始的 360 / 640 步。

可检查产物：

- `results/baseline/smoke_seed_0/`：配置、软件/硬件与参数记录、源码快照、训练日志、64/128 步验证数据及状态。
- `checkpoints/baseline/smoke_seed_0/`：两个检查点与最终模型。
- `results/baseline/smoke_seed_0/test/final/`：两个地图的逐回合 CSV、动作轨迹 JSON 和模型哈希摘要。
- `results/figures/smoke/`：已打开检查布局的学习曲线 PNG，另有 PDF 和数据表。
- `report/baseline_smoke_train.log`：短程命令行训练输出。

## 正式实验仍需完成

运行 `bash scripts/run_baseline.sh` 完成 seeds 0、1、2 的三次正式训练，再运行 `bash scripts/run_evaluation.sh baseline`。所有阶段保持固定配置与相同设备，不根据最终测试结果挑选模型。

主要限制：不同回合种子不保证地图布局互斥；三个训练种子的统计不确定性较大；验证需要额外时间但不计入训练步数。视频、成败轨迹图、完整跨种子最终测试对比、报告和幻灯片属于后续阶段。
