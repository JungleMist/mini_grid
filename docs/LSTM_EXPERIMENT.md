# 单帧 CNN + LSTM 实验

本次实现仅在本地完成，不连接实验服务器，也不自动运行完整训练。测试使用临时目录内的短训练，不是学习性能结果。

## 固定方法与比较范围

- 方法：SB3-Contrib 2.7.0 RecurrentPPO，CnnLstmPolicy；沿用原有 128 维 CNN 特征提取器与 64/64 actor、critic MLP。
- 输入：单帧符号观测 `(3, 7, 7)`，不叠帧、不增加特权状态。
- 循环结构：actor、critic 各一层 128 维 LSTM，不共享 LSTM。策略总参数约 431,288，其中 LSTM 参数 264,192；最终实际参数量、依赖、耗时写入 runtime.json。
- 种子：0–9，每种子在 6×6 上训练 1M 环境步；每 50K 步使用原验证种子 10000–10099。
- 除新增的循环结构与 recurrent PPO 所需序列处理外，PPO 标量超参数保持不变。Recurrent PPO 使用带序列边界及填充的批次，不能把相同 batch_size 当作完全相同的优化行为。
- 最终比较：只用 final.zip，在原协议 20000–20099 上分别测试 6×6/8×8；开发诊断使用 30000–30199。预留 40000–40499 不自动评估。
- 所有回合在开始时清空评估隐藏状态，回合内逐步传递状态。训练自身的 rollout LSTM 状态不交给评估使用；验证也不改变训练的随机数状态。
- 分段 learn() 使用 reset_num_timesteps=False 保留训练环境及循环状态。短测试比较不同验证间隔下的最终参数，以检查分段和验证不会改变训练过程。

LSTM 的结果可以回答“在这个预算和实现下，循环策略是否优于 K=1/K=4”。它不能单独证明长期记忆的必要性：容量、初始化及优化方式也改变；失败也可能来自训练不足。原协议测试已被观察，应表述为方法比较，不是新的盲测。

## 本地手动运行

在项目根目录安装依赖：

```bash
.venv/bin/python -m pip install -r requirements-lstm.txt
```

若该虚拟环境没有 pip，可使用：

```bash
uv pip install --python .venv/bin/python -r requirements-lstm.txt
```

先执行本地测试：

```bash
.venv/bin/python -m pytest -q
```

完整十种子训练、原协议评估及开发诊断（由用户手动启动，顺序运行）：

```bash
bash scripts/run_lstm.sh
```

也可以只启动一个正式种子：

```bash
.venv/bin/python src/train_minigrid.py --config configs/lstm.yaml --seed 0
```

完整十种子结束后比较三种方法：

```bash
.venv/bin/python src/compare_lstm.py \
  --reference-dir results/analysis/paired_extension_20261101/comparison_cumulative10 \
  --lstm-dir results/lstm \
  --output-dir results/analysis/lstm_vs_ppo_10seeds
```

比较输出包括三方法逐种子指标、均值/标准差、LSTM 对各对照的配对差值与探索性 bootstrap 区间。区间以训练种子为单位重采样；阈值未达到和零成功回合的路径长度保留缺失值，不填零、不排除整个失败种子。

LSTM 结果会核验完整预算、20 个验证检查点及逐回合奖励、训练配置、依赖版本、原协议测试种子，以及模型文件/训练摘要/测试摘要三方 SHA256。历史对照是导入的已审计十种子汇总；比较命令对导入文件存哈希，但不会重新核验历史原始运行，输出审计会明确说明。需要完整复核对照时，应另用 compare.py 在原始证据目录重建对照汇总。

运行目录已存在会拒绝覆盖，部分训练不自动续训。完整实验失败时应保留原证据，并用新的运行名重跑；比较入口默认读取 seed_0 至 seed_9，若采用其他名称，需要明确整理证据映射后再比较。

## 如何判断结果

预先关注 6×6 与 8×8 最终成功率、验证 AUC、未学会的种子比例、后期回落与耗时。达到 80% 的步数只统计定义的值，必须同时报告达到阈值的种子数。

- 若跨种子稳定提高 8×8 成功率及门后导航，同时学习失败没有增加：支持这个循环方法更有效，且与利用历史信息一致。
- 若只提高 6×6、8×8 不改善：训练任务收益不能外推为尺寸泛化或长期记忆收益。
- 若提升来自一两个种子、置信区间宽或失败率较高：证据不足。
- 若表现更差：只能说明当前 LSTM 配置和预算没有优势，不能推出任务不需要长期记忆。

官方接口依据：[Recurrent PPO 文档](https://sb3-contrib.readthedocs.io/en/v2.7.0/modules/ppo_recurrent.html)。本地实现及测试使用固定的 sb3-contrib 2.7.0。
