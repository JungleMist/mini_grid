"""Audit transferred baseline records and regenerate analysis without model training."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from src.metrics import episode_metrics, learning_metrics

OUT = ROOT / "results/analysis/baseline_20261031"
OUT.mkdir(parents=True, exist_ok=True)
rows, curves, failures, checks, fingerprints = [], [], [], [], {}
configs, runtimes, matrices = [], [], []
for seed in range(3):
    run = ROOT / f"results/baseline/seed_{seed}"
    def read(name):
        path = run / name
        fingerprints[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path
    cfg = yaml.safe_load(read("config.yaml").read_text())
    runtime = json.loads(read("runtime.json").read_text())
    summary = json.loads(read("summary.json").read_text())
    status = json.loads(read("status.json").read_text())
    seeds = json.loads(read("evaluation_seeds.json").read_text())
    hashes = json.loads(read("source_hashes.json").read_text())
    for name, expected_hash in hashes.items():
        assert hashlib.sha256(read("source/" + name).read_bytes()).hexdigest() == expected_hash
    assert cfg["seed"] == seed and cfg["frame_stack"] == 1
    assert status == {"status": "complete", "environment_steps": 1000000}
    assert summary["environment_steps"] == cfg["total_steps"] == 1000000
    assert seeds["validation"] == list(range(10000, 10100))
    assert seeds["test"] == list(range(20000, 20100))
    config_base = {k: v for k, v in cfg.items() if k != "seed"}
    configs.append(config_base)
    runtimes.append(runtime)
    curve = pd.read_csv(read("validation.csv"))
    assert curve.environment_steps.tolist() == list(range(50000, 1000001, 50000))
    assert len(list(run.glob("validation_*_episodes.csv"))) == 20
    matrix = []
    for _, point in curve.iterrows():
        step = int(point.environment_steps)
        raw = pd.read_csv(read(f"validation_{step:07d}_episodes.csv"))
        assert len(raw) == 100 and raw.episode.tolist() == list(range(100))
        assert raw.episode_seed.tolist() == seeds["validation"]
        assert raw.environment_steps.eq(step).all() and raw.training_seed.eq(seed).all()
        assert raw.steps.between(1, 360).all()
        assert raw.success.eq(raw["return"] > 0).all()
        assert raw.loc[~raw.success, "steps"].eq(360).all()
        assert raw.loc[~raw.success, "truncated"].all()
        assert raw.loc[raw.success, "terminated"].all()
        expected_reward = np.where(raw.success, 1 - 0.9 * raw.steps / 360, 0)
        np.testing.assert_allclose(raw["return"], expected_reward, atol=1e-7)
        stats = episode_metrics(raw.to_dict("records"))
        for key in ("success_rate", "mean_return", "median_successful_steps"):
            assert (stats[key] is None and pd.isna(point[key])) or np.isclose(stats[key], point[key])
        matrix.append(raw.success.to_numpy())
        if step == 1000000:
            failures.extend(raw.loc[~raw.success].to_dict("records"))
    matrices.append(np.asarray(matrix))
    learn = learning_metrics(curve.to_dict("records"))
    for key, value in learn.items():
        assert np.isclose(value, summary[key])
    for key, value in episode_metrics(raw.to_dict("records")).items():
        assert np.isclose(value, summary["final_validation"][key])
    train = pd.read_csv(read("train.monitor.csv"), comment="#")
    train["environment_steps"] = train.l.cumsum()
    assert train.environment_steps.iloc[-1] <= 1000000
    assert 1000000 - train.environment_steps.iloc[-1] < 360
    log = pd.read_csv(read("logs/progress.csv"))
    observed = log["time/total_timesteps"].dropna().astype(int)
    assert observed.tolist() == list(range(2000, 1000001, 2000))
    assert int(log["train/n_updates"].dropna().iloc[-1]) == 5000
    rolling_train = []
    for step in curve.environment_steps:
        window = train[(train.environment_steps > step - 10000) & (train.environment_steps <= step)]
        rolling_train.append(window.is_success.mean())
    curve["train_last10k_success_rate"] = rolling_train
    curve["training_seed"] = seed
    curves.append(curve)
    first_nonzero = int(curve.loc[curve.success_rate.gt(0), "environment_steps"].iloc[0])
    # Descriptive suffix measure; the proposal's primary threshold remains FIRST crossing.
    stable = next(int(curve.iloc[i].environment_steps) for i in range(len(curve))
                  if curve.success_rate.iloc[i:].ge(0.8).all())
    rows.append({"training_seed": seed, **episode_metrics(raw.to_dict("records")), **learn,
                 "first_positive_validation_steps": first_nonzero,
                 "all_remaining_checkpoints_at_least_80_steps": stable,
                 "max_adjacent_drop_pp": float(-curve.success_rate.diff().min() * 100),
                 "training_minutes": summary["train_seconds"] / 60,
                 "validation_minutes": summary["evaluation_seconds"] / 60,
                 "wall_clock_minutes": summary["wall_clock_seconds"] / 60,
                 "completed_training_episodes": len(train),
                 "completed_training_steps": int(train.l.sum()),
                 "training_last100_success_rate": float(train.tail(100).is_success.mean())})
    checks.append({"training_seed": seed, "source_hashes_verified": len(hashes),
                   "validation_checkpoints_verified": len(curve), "validation_episodes_verified": 2000,
                   "ppo_rollouts_logged": len(observed), "ppo_epochs_logged": 5000,
                   "local_final_model_present": (ROOT / f"checkpoints/baseline/seed_{seed}/final.zip").exists(),
                   "local_test_summary_present": (run / "test/final/summary.json").exists()})
assert configs[0] == configs[1] == configs[2]
assert len({r["git_revision"] for r in runtimes}) == 1
assert len({json.dumps(r["packages"], sort_keys=True) for r in runtimes}) == 1
data, per_seed = pd.concat(curves), pd.DataFrame(rows)
per_seed.to_csv(OUT / "per_seed_metrics.csv", index=False)
data.to_csv(OUT / "learning_curves.csv", index=False)
pd.DataFrame(failures).to_csv(OUT / "final_validation_failures.csv", index=False)
audit = {"checks": checks, "same_config_except_seed": True, "same_runtime_packages": True,
         "source_revision": runtimes[0]["git_revision"], "actual_device": runtimes[0]["device"],
         "validation_episode_count": 6000, "input_sha256": fingerprints,
         "missing": ["formal model checkpoints", "formal final 6x6 and 8x8 test results", "improved runs"]}
(OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
aggregate = {key: {"mean": float(per_seed[key].mean()), "sample_sd": float(per_seed[key].std(ddof=1))}
             for key in ["success_rate", "mean_return", "normalized_training_auc", "steps_to_80_percent",
                         "training_minutes", "validation_minutes", "wall_clock_minutes"]}
(OUT / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n")

colors = ["#0072B2", "#D55E00", "#009E73"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
stats = data.groupby("environment_steps").success_rate.agg(["mean", "std"])
x = stats.index.to_numpy() / 1000
axes[0].fill_between(x, (stats["mean"]-stats["std"]).clip(0, 1),
                    (stats["mean"]+stats["std"]).clip(0, 1), alpha=.16, color="gray", label="Mean ± sample SD")
for seed, color in enumerate(colors):
    c = curves[seed]
    axes[0].plot(c.environment_steps / 1000, c.success_rate, ".-", color=color, label=f"Seed {seed}")
    axes[1].plot(c.environment_steps / 1000, c.train_last10k_success_rate, color=color, label=f"Seed {seed} training (sampled)")
    axes[1].plot(c.environment_steps / 1000, c.success_rate, "--", color=color, alpha=.7)
axes[0].plot(x, stats["mean"], color="black", lw=2, label="Mean")
for ax in axes:
    ax.axhline(.8, ls=":", color="gray")
    ax.set(xlabel="Environment steps (thousands)", ylabel="Episode success rate", ylim=(-.03, 1.04))
    ax.grid(alpha=.15)
    ax.legend(fontsize=8, loc="lower right")
axes[0].set_title("Fixed 6x6 validation: 100 episodes / seed / checkpoint")
axes[1].set_title("Solid: last 10K training steps; dashed: validation\nDifferent episodes and action-selection rules")
fig.savefig(OUT / "baseline_learning.png", dpi=180)
fig.savefig(OUT / "baseline_learning.pdf")
plt.close(fig)
fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True, layout="constrained")
for seed, ax in enumerate(axes):
    ax.imshow(matrices[seed], aspect="auto", interpolation="nearest", cmap="RdYlGn", vmin=0, vmax=1,
              extent=(-.5, 99.5, 1025, 25))
    ax.set(ylabel=f"Seed {seed}\nTraining steps (K)", yticks=[50, 250, 500, 750, 1000])
axes[0].set_title("Fixed validation episode outcomes (green = success, red = timeout)\nSame episode seeds at every checkpoint")
axes[-1].set(xlabel="Validation episode seed = 10000 + index")
fig.savefig(OUT / "validation_outcomes.png", dpi=180)
plt.close(fig)
print(per_seed.to_string(index=False))
print(json.dumps(aggregate, indent=2))
print("Audit passed; output:", OUT)
