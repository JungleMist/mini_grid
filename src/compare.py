"""Audit and compare the paired K=1/K=4 experiment; never trains or selects models."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src.environments import ENV_IDS
from src.evaluate import EPISODE_COLUMNS
from src.experiment import ROOT, validate_config, write_json
from src.metrics import episode_metrics, learning_metrics
from src.visualize import plot_comparison, plot_trajectory_cases

SEEDS = (0, 1, 2)
CHECKPOINTS = tuple(range(50000, 1000001, 50000))
VALIDATION_SEEDS = list(range(10000, 10100))
TEST_SEEDS = list(range(20000, 20100))
KEY_PACKAGES = ("torch", "numpy", "gymnasium", "stable-baselines3", "minigrid")
EPISODE_METRICS = ("success_rate", "mean_return", "median_successful_steps")
LEARNING_METRICS = ("training_auc", "normalized_training_auc", "steps_to_80_percent")
TIME_METRICS = ("train_seconds", "evaluation_seconds", "wall_clock_seconds")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_values(actual, expected, context):
    """Compare selected recomputed fields, including nullable metrics."""
    for key, value in expected.items():
        require(key in actual, f"{context}: missing {key}")
        got = actual[key]
        if value is None:
            require(got is None or (isinstance(got, float) and np.isnan(got)),
                    f"{context}: {key} should be null")
        else:
            require(isinstance(got, (int, float, np.number)) and np.isfinite(got)
                    and np.isclose(got, value, rtol=1e-8, atol=1e-8),
                    f"{context}: inconsistent {key}: {got!r} vs {value!r}")


class Inputs:
    def __init__(self):
        self.hashes = {}

    def read(self, path):
        path = Path(path)
        data = path.read_bytes()
        self.hashes[str(path.resolve())] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8")

    def json(self, path):
        return json.loads(self.read(path))

    def csv(self, path):
        from io import StringIO
        return pd.read_csv(StringIO(self.read(path)))


def verify_episodes(table, episode_seeds, max_steps, context):
    require(set(EPISODE_COLUMNS) <= set(table.columns), f"{context}: missing episode columns")
    require(table.episode_seed.tolist() == episode_seeds, f"{context}: episode seeds/order differ")
    require(table.episode.tolist() == list(range(len(episode_seeds))), f"{context}: episode indices differ")
    rows = table.to_dict("records")
    for row in rows:
        for key in ("success", "terminated", "truncated"):
            require(type(row[key]) is bool, f"{context}: {key} must be boolean")
        steps, reward = row["steps"], row["return"]
        require(isinstance(steps, int) and 1 <= steps <= max_steps, f"{context}: invalid steps")
        require(row["success"] == row["terminated"] and row["truncated"] == (steps == max_steps),
                f"{context}: inconsistent native termination")
        expected_reward = 1 - .9 * steps / max_steps if row["success"] else 0
        require(np.isfinite(reward) and np.isclose(reward, expected_reward, atol=1e-7, rtol=1e-7),
                f"{context}: inconsistent native reward")
        require(row["success"] or row["truncated"], f"{context}: unfinished episode")
    return episode_metrics(rows)


def paired_statistics(per_seed, training_seeds=SEEDS):
    """Long tables retain missing thresholds and never impute unsuccessful steps."""
    metrics = EPISODE_METRICS + LEARNING_METRICS + TIME_METRICS
    aggregate, paired = [], []
    for (experiment, split), group in per_seed.groupby(["experiment", "split"], sort=True):
        for metric in metrics:
            if metric not in group or (split != "validation" and metric not in EPISODE_METRICS):
                continue
            values = group[metric].dropna()
            aggregate.append({"experiment": experiment, "split": split, "metric": metric,
                              "n_defined": len(values), "n_training_seeds": len(group),
                              "mean": float(values.mean()) if len(values) else None,
                              "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None})
    for split, group in per_seed.groupby("split", sort=True):
        for seed in training_seeds:
            pair = group[group.training_seed == seed].set_index("experiment")
            require(set(pair.index) == {"baseline", "improved"} and len(pair) == 2,
                    f"{split}: missing/duplicate paired seed {seed}")
            for metric in metrics:
                if metric not in pair or (split != "validation" and metric not in EPISODE_METRICS):
                    continue
                baseline, improved = pair.loc["baseline", metric], pair.loc["improved", metric]
                paired.append({"split": split, "training_seed": seed, "metric": metric,
                               "baseline": None if pd.isna(baseline) else float(baseline),
                               "improved": None if pd.isna(improved) else float(improved),
                               "delta": float(improved - baseline)
                               if pd.notna(improved) and pd.notna(baseline) else None})
    paired_frame = pd.DataFrame(paired)
    differences = []
    for (split, metric), group in paired_frame.groupby(["split", "metric"], sort=True):
        values = group.delta.dropna()
        differences.append({"split": split, "metric": metric, "n_defined_pairs": len(values),
                            "mean_delta": float(values.mean()) if len(values) else None,
                            "sample_sd_delta": float(values.std(ddof=1)) if len(values) > 1 else None})
    return pd.DataFrame(aggregate), paired_frame, pd.DataFrame(differences)


def compare_runs(baseline_dir, improved_dir, output_dir, validation_only=False, training_seeds=SEEDS):
    training_seeds = tuple(training_seeds)
    require(bool(training_seeds) and len(set(training_seeds)) == len(training_seeds)
            and all(type(seed) is int and seed >= 0 for seed in training_seeds),
            "training_seeds must be distinct nonnegative integers")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    runs = [(name, stack, seed, Path(root) / f"seed_{seed}")
            for name, stack, root in (("baseline", 1, baseline_dir), ("improved", 4, improved_dir))
            for seed in training_seeds]
    missing = []
    for _, _, _, run in runs:
        if not run.is_dir():
            missing.append(str(run))
            continue
        files = ["config.yaml", "status.json", "summary.json", "runtime.json",
                 "evaluation_seeds.json", "validation.csv"]
        files += [f"validation_{step:07d}_episodes.csv" for step in CHECKPOINTS]
        if not validation_only:
            files += ["test/final/summary.json"]
            files += [f"test/final/{env_id}_episodes.csv" for env_id in ENV_IDS]
        missing.extend(str(run / filename) for filename in files if not (run / filename).is_file())
    require(not missing, "Missing required experiment inputs:\n" + "\n".join(missing))
    inputs = Inputs()
    all_curves, per_seed, runtime_records, trajectory_sets, warnings = [], [], [], {}, []
    reference_config = reference_packages = None
    missing_test_seed_labels = []
    verified_models = []
    for name, stack, seed, run in runs:
        context = str(run)
        config = yaml.safe_load(inputs.read(run / "config.yaml"))
        validate_config(config)
        require(config["experiment"] == name and config["frame_stack"] == stack and config["seed"] == seed,
                f"{context}: experiment/stack/seed identity differs")
        require(seed in config["seeds"] and config["total_steps"] == 1000000
                and config["eval_interval"] == 50000 and config["eval_episodes"] == 100
                and config["validation_seed_start"] == 10000 and config["test_seed_start"] == 20000,
                f"{context}: not the fixed formal budget/evaluation configuration")
        # An extension may list more eligible seeds than the historical cohort.
        comparable = {key: value for key, value in config.items()
                      if key not in ("experiment", "frame_stack", "seed", "seeds")}
        if reference_config is None:
            reference_config = comparable
        require(comparable == reference_config, f"{context}: uncontrolled configuration difference")
        status = inputs.json(run / "status.json")
        require(status == {"status": "complete", "environment_steps": 1000000},
                f"{context}: incomplete training status")
        seeds = inputs.json(run / "evaluation_seeds.json")
        require(seeds == {"validation": VALIDATION_SEEDS, "test": TEST_SEEDS},
                f"{context}: saved evaluation lists differ")
        runtime = inputs.json(run / "runtime.json")
        packages = {re.sub(r"[-_.]+", "-", key).lower(): value
                    for key, value in runtime["packages"].items()}
        require(all(key in packages for key in KEY_PACKAGES), f"{context}: missing training dependency versions")
        versions = {key: packages[key] for key in KEY_PACKAGES}
        if reference_packages is None:
            reference_packages = versions
        require(versions == reference_packages, f"{context}: training dependency versions differ")
        require(runtime["observation_shape"] == [3 * stack, 7, 7], f"{context}: wrong observation shape")
        runtime_records.append({"experiment": name, "training_seed": seed,
                                **{key: runtime.get(key) for key in
                                   ("platform", "processor", "device", "cuda_device", "python",
                                    "policy_parameters", "feature_parameters")}})
        summary = inputs.json(run / "summary.json")
        require(summary["environment_steps"] == 1000000 and summary["training_seed"] == seed
                and Path(summary["final_checkpoint"]).name == "final.zip", f"{context}: not a final model summary")
        curve = inputs.csv(run / "validation.csv")
        require(tuple(curve.environment_steps) == CHECKPOINTS, f"{context}: incomplete checkpoint grid")
        for _, checkpoint in curve.iterrows():
            step = int(checkpoint.environment_steps)
            episodes = inputs.csv(run / f"validation_{step:07d}_episodes.csv")
            require((episodes.training_seed == seed).all() and (episodes.environment_steps == step).all(),
                    f"{context}/{step}: episode checkpoint identity differs")
            metrics = verify_episodes(episodes, VALIDATION_SEEDS, 360, f"{context}/{step}")
            check_values(checkpoint, metrics, f"{context}/{step}")
        recomputed = learning_metrics(curve.to_dict("records"))
        check_values(summary, recomputed, context)
        check_values(summary["final_validation"],
                     {key: None if pd.isna(curve.iloc[-1][key]) else curve.iloc[-1][key]
                      for key in ("environment_steps", "episodes") + EPISODE_METRICS}, context)
        for metric in TIME_METRICS:
            require(np.isfinite(summary[metric]) and summary[metric] >= 0, f"{context}: invalid {metric}")
        check_values(summary, {key: curve.iloc[-1][key] for key in ("train_seconds", "evaluation_seconds")}, context)
        require(summary["wall_clock_seconds"] >= summary["train_seconds"] + summary["evaluation_seconds"],
                f"{context}: inconsistent wall-clock time")
        all_curves.append(curve.assign(experiment=name, training_seed=seed))
        per_seed.append({"experiment": name, "training_seed": seed, "split": "validation",
                         **{key: summary["final_validation"][key] for key in EPISODE_METRICS},
                         **recomputed, **{key: summary[key] for key in TIME_METRICS},
                         "policy_parameters": runtime["policy_parameters"],
                         "feature_parameters": runtime["feature_parameters"]})
        if validation_only:
            continue
        test_dir = run / "test/final"
        test = inputs.json(test_dir / "summary.json")
        require(test["environment_steps"] == 1000000 and test["training_seed"] == seed
                and test["frame_stack"] == stack and test["deterministic"] is True
                and test["episode_seeds"] == TEST_SEEDS and Path(test["model"]).name == "final.zip",
                f"{context}: final test model/budget/seeds differ")
        require(isinstance(test["model_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", test["model_sha256"]),
                f"{context}: invalid model SHA256")
        expected_hash = summary.get("final_model_sha256")
        if expected_hash:
            require(test["model_sha256"] == expected_hash, f"{context}: test/training weight hash differs")
        model_path = Path(summary["final_checkpoint"])
        local_model = run.parent.parent.parent / "checkpoints" / name / run.name / "final.zip"
        candidate = local_model if local_model.is_file() else model_path
        if candidate.is_file():
            model_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
            inputs.hashes[str(candidate.resolve())] = model_hash
            require(model_hash == test["model_sha256"], f"{context}: local model hash differs")
            verified_models.append(str(candidate.resolve()))
        elif not expected_hash:
            warnings.append(f"{context}: legacy training summary has no model hash and weights are absent; weight/result binding unverified")
        results = test["results"]
        require(len(results) == 2 and {r["env_id"] for r in results} == set(ENV_IDS),
                f"{context}: both final test environments are required")
        for env_id, max_steps, split in zip(ENV_IDS, (360, 640), ("6x6", "8x8")):
            episodes = inputs.csv(test_dir / f"{env_id}_episodes.csv")
            if "training_seed" in episodes:
                require(episodes.training_seed.eq(seed).all(), f"{context}/{env_id}: test training seed differs")
            else:
                missing_test_seed_labels.append(str(test_dir / f"{env_id}_episodes.csv"))
            metrics = verify_episodes(episodes, TEST_SEEDS, max_steps, f"{context}/{env_id}")
            result = next(r for r in results if r["env_id"] == env_id)
            check_values(result, {**metrics, "environment_max_steps": max_steps,
                                  "evaluation_environment_steps": int(episodes.steps.sum())}, context)
            per_seed.append({"experiment": name, "training_seed": seed, "split": split,
                             **{key: metrics[key] for key in EPISODE_METRICS}})
            path = test_dir / f"{env_id}_trajectories.json"
            records = episodes.to_dict("records")
            if path.is_file():
                records = inputs.json(path)
                require(isinstance(records, list), f"{path}: expected episode list")
                verify_episodes(pd.DataFrame(records), TEST_SEEDS, max_steps, str(path))
                for raw, row in zip(episodes.to_dict("records"), records):
                    require(row.get("training_seed", seed) == seed, f"{path}: trajectory training seed differs")
                    check_values(row, {key: raw[key] for key in EPISODE_COLUMNS}, str(path))
            for row in records:
                row["training_seed"] = seed
            if any(r.get("trajectory_schema_version") != 2 or not r.get("initial_grid")
                   or not r.get("trajectory") for r in records):
                command = ["python", "src/evaluate.py", "--model", str(local_model), "--run-dir", str(run),
                           "--trajectories", "--output-dir", str(run / "test/final_diagnostics")]
                warnings.append(f"{path}: missing current diagnostics; collect into a NEW directory with: {shlex.join(command)}; "
                                "then replace the test/final input only after checking matching model SHA256 and episode lists")
            trajectory_sets.setdefault((name, split), []).extend(records)

    # The necessary first-layer change is the only permitted parameter-count difference.
    for seed in training_seeds:
        pair = [r for r in runtime_records if r["training_seed"] == seed]
        for key in ("policy_parameters", "feature_parameters"):
            require(pair[1][key] - pair[0][key] == 576, f"seed {seed}: unexpected {key} difference")
    for name in ("baseline", "improved"):
        for key in ("policy_parameters", "feature_parameters"):
            require(len({r[key] for r in runtime_records if r["experiment"] == name}) == 1,
                    f"{name}: inconsistent {key} across seeds")
    hardware = {tuple(record.get(key) for key in ("platform", "processor", "device", "cuda_device", "python"))
                for record in runtime_records}
    if len(hardware) > 1:
        warnings.append("Runtime/platform metadata differ: timing differences cannot be attributed solely to frame stacking")
    curves, per_seed = pd.concat(all_curves, ignore_index=True), pd.DataFrame(per_seed)
    aggregate, paired, differences = paired_statistics(per_seed, training_seeds)
    output_dir.mkdir(parents=True, exist_ok=False)
    for stem, table in (("learning_curves", curves), ("per_seed_metrics", per_seed),
                        ("aggregate_metrics", aggregate), ("paired_differences", paired),
                        ("paired_summary", differences)):
        table.to_csv(output_dir / f"{stem}.csv", index=False)
    plot_comparison(curves, per_seed, output_dir)
    case_audit = {}
    for (name, split), rows in trajectory_sets.items():
        case_audit[f"{name}_{split}"] = plot_trajectory_cases(rows, output_dir, f"trajectories_{name}_{split}")
    audit = {"mode": "validation_only" if validation_only else "final_test_comparison",
             "training_seeds": list(training_seeds), "budget": 1000000, "auc_interval": [50000, 1000000],
             "key_package_versions": reference_packages, "runtime_records": runtime_records,
             "legacy_test_csvs_without_training_seed": missing_test_seed_labels,
             "output_sha256": {"per_seed_metrics.csv": hashlib.sha256((output_dir / "per_seed_metrics.csv").read_bytes()).hexdigest()},
             "verified_local_models": verified_models, "warnings": warnings,
             "trajectory_cases": case_audit, "input_sha256": inputs.hashes,
             "interpretation": f"Mean and sample SD use {len(training_seeds)} training seeds. No improvement or causality is presumed."}
    write_json(output_dir / "audit.json", audit)
    # JSON roundtrip converts dataframe NaNs to nulls without allowing NaN literals.
    write_json(output_dir / "summary.json", {
        "mode": audit["mode"], "aggregate": json.loads(aggregate.to_json(orient="records", double_precision=15)),
        "paired": json.loads(differences.to_json(orient="records", double_precision=15)), "warnings": warnings})
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "results/baseline")
    parser.add_argument("--improved-dir", type=Path, default=ROOT / "results/improved")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/analysis/baseline_vs_improved")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--training-seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    try:
        output = compare_runs(args.baseline_dir, args.improved_dir, args.output_dir,
                              args.validation_only, args.training_seeds)
    except (ValueError, FileExistsError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Saved {'validation-only' if args.validation_only else 'final-test'} comparison: {output}")


if __name__ == "__main__":
    main()
