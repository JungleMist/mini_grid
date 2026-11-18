"""Synthetic formal-shaped data exercise audit failures, never model performance."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.compare import CHECKPOINTS, KEY_PACKAGES, compare_runs
from src.environments import ENV_IDS
from src.experiment import ROOT, load_config, write_json
from src.metrics import episode_metrics, learning_metrics
from src.trajectories import describe_trajectory


def test_extension_accepts_new_eligible_seed_lists(experiment):
    import shutil
    for name in ("baseline", "improved"):
        run = experiment / name / "seed_3"
        shutil.copytree(experiment / name / "seed_2", run)
        config = load_config(run / "config.yaml")
        config.update(seed=3, seeds=list(range(10)))
        (run / "config.yaml").write_text(yaml.safe_dump(config))
        for path in run.rglob("*.csv"):
            table = pd.read_csv(path)
            if "training_seed" in table:
                table["training_seed"] = 3
                table.to_csv(path, index=False)
        for path in (run / "summary.json", run / "test/final/summary.json"):
            summary = json.loads(path.read_text())
            summary["training_seed"] = 3
            write_json(path, summary)
    output = compare(experiment, training_seeds=(0, 1, 2, 3))
    audit = json.loads((output / "audit.json").read_text())
    assert audit["training_seeds"] == [0, 1, 2, 3]
    summary = pd.read_csv(output / "paired_summary.csv")
    assert summary[summary.metric == "success_rate"].n_defined_pairs.eq(4).all()
    assert set(pd.read_csv(output / "paired_differences.csv").training_seed) == {0, 1, 2, 3}


def test_extension_rejects_incomplete_or_duplicate_pairs(experiment):
    with pytest.raises(ValueError, match="Missing required"):
        compare(experiment, training_seeds=(0, 1, 2, 3))
    with pytest.raises(ValueError, match="distinct"):
        compare(experiment, training_seeds=(0, 0))


def episodes(seed_start, successes, max_steps):
    return [{"episode": index, "episode_seed": seed_start + index,
             "success": index < successes, "return": 1 - .9 * 20 / max_steps if index < successes else 0,
             "steps": 20 if index < successes else max_steps,
             "terminated": index < successes, "truncated": index >= successes}
            for index in range(100)]


@pytest.fixture
def experiment(tmp_path):
    for name, stack in (("baseline", 1), ("improved", 4)):
        for seed in range(3):
            run = tmp_path / name / f"seed_{seed}"
            run.mkdir(parents=True)
            config = load_config(ROOT / "configs/baseline.yaml")
            config.update(experiment=name, frame_stack=stack, seed=seed)
            (run / "config.yaml").write_text(yaml.safe_dump(config))
            write_json(run / "status.json", {"status": "complete", "environment_steps": 1000000})
            write_json(run / "evaluation_seeds.json", {"validation": list(range(10000, 10100)),
                                                        "test": list(range(20000, 20100))})
            write_json(run / "runtime.json", {
                "packages": {key: "synthetic-test-version" for key in KEY_PACKAGES},
                "observation_shape": [3 * stack, 7, 7], "device": "cpu", "platform": "fixture",
                "processor": "fixture", "python": "fixture", "cuda_device": None,
                "policy_parameters": 167096 + (576 if stack == 4 else 0),
                "feature_parameters": 141744 + (576 if stack == 4 else 0)})
            successes = min(100, seed * 50 + (10 if stack == 4 else 0))
            rows = episodes(10000, successes, 360)
            metrics = episode_metrics(rows)
            curve = []
            for step in CHECKPOINTS:
                pd.DataFrame([{**row, "environment_steps": step, "training_seed": seed}
                              for row in rows]).to_csv(run / f"validation_{step:07d}_episodes.csv", index=False)
                curve.append({"environment_steps": step, **metrics, "train_seconds": step / 1000,
                              "evaluation_seconds": step / 10000, "elapsed_seconds": step / 900})
            pd.DataFrame(curve).to_csv(run / "validation.csv", index=False)
            model = f"/not-a-real-experiment/{name}/seed_{seed}/final.zip"
            write_json(run / "summary.json", {
                "environment_steps": 1000000, "training_seed": seed,
                "final_checkpoint": model, "final_model_sha256": "a" * 64,
                "final_validation": curve[-1], **learning_metrics(curve),
                "train_seconds": 1000, "evaluation_seconds": 100, "wall_clock_seconds": 1200})
            test = run / "test/final"
            test.mkdir(parents=True)
            results = []
            for env_id, max_steps in zip(ENV_IDS, (360, 640)):
                test_rows = episodes(20000, successes, max_steps)
                pd.DataFrame(test_rows).to_csv(test / f"{env_id}_episodes.csv", index=False)
                results.append({"env_id": env_id, **episode_metrics(test_rows),
                                "environment_max_steps": max_steps,
                                "evaluation_environment_steps": sum(row["steps"] for row in test_rows)})
            write_json(test / "summary.json", {
                "environment_steps": 1000000, "training_seed": seed, "frame_stack": stack,
                "deterministic": True, "model": model, "model_sha256": "a" * 64,
                "episode_seeds": list(range(20000, 20100)), "results": results})
    return tmp_path


def compare(root, output="comparison", **kwargs):
    return compare_runs(root / "baseline", root / "improved", root / output, **kwargs)


def test_full_comparison_recomputes_and_exports(experiment):
    output = compare(experiment)
    aggregate = pd.read_csv(output / "aggregate_metrics.csv")
    value = aggregate[(aggregate.experiment == "baseline") & (aggregate.split == "6x6")
                      & (aggregate.metric == "success_rate")].iloc[0]
    assert value["mean"] == .5
    assert value.sample_sd == .5
    paired = pd.read_csv(output / "paired_summary.csv")
    value = paired[(paired.split == "6x6") & (paired.metric == "success_rate")].iloc[0]
    assert value.mean_delta == pytest.approx(1 / 15)
    assert value.sample_sd_delta == pytest.approx(np.std([.1, .1, 0], ddof=1))
    metrics = pd.read_csv(output / "per_seed_metrics.csv")
    baseline_zero = metrics[(metrics.experiment == "baseline") & (metrics.training_seed == 0)]
    assert baseline_zero.median_successful_steps.isna().all()
    assert baseline_zero.steps_to_80_percent.isna().all()
    assert len(metrics) == 18
    summary = json.loads((output / "summary.json").read_text())
    assert summary["mode"] == "final_test_comparison"
    assert "NaN" not in (output / "summary.json").read_text()
    audit = json.loads((output / "audit.json").read_text())
    assert len(audit["input_sha256"]) == 174
    assert any("diagnostics" in warning for warning in audit["warnings"])
    assert audit["trajectory_cases"]["baseline_6x6"]["missing_diagnostics"] == 300
    for figure in ("learning_curves", "steps_to_80_percent", "final_success_rates"):
        assert (output / f"{figure}.png").stat().st_size > 0
        assert (output / f"{figure}.pdf").stat().st_size > 0
    with pytest.raises(FileExistsError):
        compare(experiment)


def mutate_json(path, mutate):
    data = json.loads(path.read_text())
    mutate(data)
    write_json(path, data)


@pytest.mark.parametrize("filename,mutation,message", [
    ("test/final/summary.json", lambda d: d.update(environment_steps=950000), "final test model/budget"),
    ("test/final/summary.json", lambda d: d.update(model="/somewhere/ppo_0950000_steps.zip"), "final test model/budget"),
    ("test/final/summary.json", lambda d: d.update(model_sha256="b" * 64), "weight hash differs"),
    ("evaluation_seeds.json", lambda d: d["test"].__setitem__(0, 30000), "evaluation lists differ"),
    ("runtime.json", lambda d: d["packages"].update(torch="different"), "dependency versions differ"),
    ("summary.json", lambda d: d.update(normalized_training_auc=.9), "normalized_training_auc"),
    ("summary.json", lambda d: d["final_validation"].update(success_rate=.9), "success_rate"),
    ("status.json", lambda d: d.update(status="failed"), "incomplete training"),
])
def test_refuses_invalid_provenance(experiment, filename, mutation, message):
    mutate_json(experiment / "improved/seed_0" / filename, mutation)
    with pytest.raises(ValueError, match=message):
        compare(experiment)
    assert not (experiment / "comparison").exists()


def test_refuses_configuration_difference(experiment):
    path = experiment / "improved/seed_0/config.yaml"
    config = yaml.safe_load(path.read_text())
    config["ppo"]["learning_rate"] = .001
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="uncontrolled configuration"):
        compare(experiment)


def test_refuses_missing_seed_and_lists_inputs(experiment):
    (experiment / "improved/seed_2/config.yaml").unlink()
    with pytest.raises(ValueError, match="improved/seed_2/config.yaml"):
        compare(experiment)


def test_refuses_corrupt_episode_metrics(experiment):
    path = experiment / "improved/seed_0/validation_0050000_episodes.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "return"] = 0
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="native reward"):
        compare(experiment)


def test_validation_only_ignores_final_test_but_labels_outputs(experiment, monkeypatch):
    import src.compare as module
    monkeypatch.setattr(module, "plot_comparison", lambda *args: None)
    (experiment / "improved/seed_0/test/final/summary.json").unlink()
    mutate_json(experiment / "improved/seed_0/runtime.json", lambda d: d.update(platform="other-platform"))
    output = compare(experiment, validation_only=True)
    metrics = pd.read_csv(output / "per_seed_metrics.csv")
    assert set(metrics.split) == {"validation"}
    audit = json.loads((output / "audit.json").read_text())
    assert audit["mode"] == "validation_only"
    assert any("timing differences" in warning for warning in audit["warnings"])
    assert not (output / "final_success_rates.png").exists()


def test_comparison_loads_diagnostics_and_selects_ordered_cases(experiment, monkeypatch):
    import src.compare as module
    monkeypatch.setattr(module, "plot_comparison", lambda *args: None)
    path = experiment / "baseline/seed_1/test/final" / f"{ENV_IDS[0]}_trajectories.json"
    rows = episodes(20000, 50, 360)
    before = {"position": [1, 1], "direction": 0, "carrying": None, "doors": []}
    grid = [[[1, 0, 0] for _ in range(6)] for _ in range(6)]
    grid[2][1] = [8, 1, 0]
    for row in rows:
        trajectory = []
        for step in range(row["steps"]):
            reached = row["success"] and step == row["steps"] - 1
            after = {**before, "position": [2, 1]} if reached else before
            trajectory.append({"step": step, "position": [1, 1], "direction": 0,
                               "action": 2 if reached else 6, "state_after": after,
                               "events": ["reached_goal"] if reached else []})
        row.update(trajectory_schema_version=2, grid_axes="xyc", initial_grid=grid,
                   initial_state=before, trajectory=trajectory, **describe_trajectory(trajectory))
    write_json(path, rows)
    output = compare(experiment)
    audit = json.loads((output / "audit.json").read_text())
    cases = audit["trajectory_cases"]["baseline_6x6"]
    assert [r["episode_seed"] for r in cases["selected"]] == [20000, 20001, 20050, 20051]
    assert cases["missing_diagnostics"] == 200
    assert cases["available_failures"] == cases["available_successes"] == 50
    assert (output / "trajectories_baseline_6x6.png").stat().st_size > 0


def test_rejects_mislabelled_test_episodes(experiment):
    path = experiment / "baseline/seed_0/test/final" / f"{ENV_IDS[0]}_episodes.csv"
    pd.read_csv(path).assign(training_seed=9).to_csv(path, index=False)
    with pytest.raises(ValueError, match="test training seed differs"):
        compare(experiment)
