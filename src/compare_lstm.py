"""Compare final LSTM policies with an explicitly supplied historical PPO summary."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import re

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src.compare import CHECKPOINTS, TEST_SEEDS, VALIDATION_SEEDS, Inputs, check_values, require, verify_episodes
from src.environments import ENV_IDS
from src.experiment import ROOT, load_config, validate_config, write_json
from src.metrics import learning_metrics


def compare_lstm(reference_dir, lstm_dir, output_dir, *, records_only=False):
    reference_dir, lstm_dir, output_dir = map(Path, (reference_dir, lstm_dir, output_dir))
    if output_dir.exists():
        raise FileExistsError(output_dir)
    inputs = Inputs()
    audit = inputs.json(reference_dir / "audit.json")
    seeds = audit["training_seeds"]
    require(seeds == list(range(10)) and audit["mode"] == "final_test_comparison"
            and audit["budget"] == 1000000 and not audit["warnings"],
            "Reference must be an audited, warning-free ten-seed final comparison")
    reference = inputs.csv(reference_dir / "per_seed_metrics.csv")
    filename = "per_seed_metrics.csv"
    expected_hash = audit.get("output_sha256", {}).get(filename)
    if expected_hash is None:
        # The archived comparison predates output hashes. Its delivery manifest binds both files.
        archive = "results/analysis/paired_extension_20261101/comparison_cumulative10"
        manifest = inputs.json(ROOT / "delivery/20261104/SHA256SUMS.json")
        require(inputs.hashes[str((reference_dir / "audit.json").resolve())] == manifest[f"{archive}/audit.json"],
                "Unbound reference audit; regenerate the PPO comparison")
        expected_hash = manifest[f"{archive}/{filename}"]
    require(inputs.hashes[str((reference_dir / filename).resolve())] == expected_hash,
            "Reference metrics hash differs")
    for name in ("baseline", "improved"):
        for split in ("validation", "6x6", "8x8"):
            group = reference[(reference.experiment == name) & (reference.split == split)]
            require(sorted(group.training_seed.tolist()) == seeds, "Incomplete reference seed pairs")
    controls = load_config(ROOT / "configs/extension_baseline.yaml")
    recurrent_config = load_config(ROOT / "configs/lstm.yaml")["recurrent"]
    parameter_counts = None
    records = reference.to_dict("records")
    for seed in seeds:
        run = lstm_dir / f"seed_{seed}"
        config = yaml.safe_load(inputs.read(run / "config.yaml"))
        validate_config(config)
        require(config["algo"] == "recurrent_ppo" and config["experiment"] == "lstm"
                and config["seed"] == seed, "Wrong LSTM run identity")
        require({k: v for k, v in config.items() if k not in ("algo", "experiment", "recurrent", "seed")}
                == {k: v for k, v in controls.items() if k not in ("algo", "experiment", "recurrent", "seed")},
                "LSTM and declared PPO controls differ")
        require(inputs.json(run / "status.json") == {"status": "complete", "environment_steps": 1000000},
                "Incomplete LSTM training")
        require(inputs.json(run / "evaluation_seeds.json") ==
                {"validation": VALIDATION_SEEDS, "test": TEST_SEEDS}, "Evaluation seed lists differ")
        require(config["recurrent"] == recurrent_config, "LSTM architecture differs")
        runtime = inputs.json(run / "runtime.json")
        counts = (runtime["policy_parameters"], runtime["recurrent_parameters"])
        if parameter_counts is None:
            parameter_counts = counts
        require(counts == parameter_counts, "LSTM parameter counts differ across seeds")
        packages = {re.sub(r"[-_.]+", "-", name).lower(): version
                    for name, version in runtime["packages"].items()}
        for package, version in audit["key_package_versions"].items():
            require(packages.get(package) == version, f"Dependency differs: {package}")
        require(packages.get("sb3-contrib") == "2.7.0",
                "Expected sb3-contrib 2.7.0")
        require(runtime["device"] == "cpu" and runtime["observation_shape"] == [3, 7, 7]
                and runtime["algorithm"] == "recurrent_ppo" and runtime["recurrent_parameters"] > 0,
                "LSTM runtime identity differs")
        curve = inputs.csv(run / "validation.csv")
        require(tuple(curve.environment_steps) == CHECKPOINTS, "Incomplete validation curve")
        for row in curve.to_dict("records"):
            step = int(row["environment_steps"])
            episodes = inputs.csv(run / f"validation_{step:07d}_episodes.csv")
            require((episodes.training_seed == seed).all() and (episodes.environment_steps == step).all(),
                    "Validation identity differs")
            check_values(row, verify_episodes(episodes, VALIDATION_SEEDS, 360, str(run)), str(run))
        summary = inputs.json(run / "summary.json")
        require(summary["training_seed"] == seed and summary["environment_steps"] == 1000000
                and Path(summary["final_checkpoint"]).name == "final.zip", "Not a final training summary")
        check_values(summary, learning_metrics(curve.to_dict("records")), str(run))
        final_validation = {key: None if pd.isna(value) else value
                            for key, value in curve.iloc[-1].to_dict().items()}
        check_values(summary["final_validation"], final_validation, str(run))
        test = inputs.json(run / "test/final/summary.json")
        require(test["training_seed"] == seed and test["environment_steps"] == 1000000
                and test["frame_stack"] == 1 and test["deterministic"] is True
                and test["episode_seeds"] == TEST_SEEDS, "Final test identity differs")
        model = lstm_dir.parent.parent / "checkpoints/lstm" / run.name / "final.zip"
        recorded_hash = summary["final_model_sha256"]
        require(isinstance(recorded_hash, str) and re.fullmatch(r"[0-9a-f]{64}", recorded_hash)
                and recorded_hash == test["model_sha256"], "Weight binding differs")
        if not records_only:
            weight_hash = hashlib.sha256(model.read_bytes()).hexdigest()
            inputs.hashes[str(model.resolve())] = weight_hash
            require(weight_hash == recorded_hash, "Weight binding differs")
        records.append({"experiment": "lstm", "training_seed": seed, "split": "validation",
                        **curve.iloc[-1].to_dict(), **learning_metrics(curve.to_dict("records")),
                        "policy_parameters": runtime["policy_parameters"],
                        "recurrent_parameters": runtime["recurrent_parameters"],
                        "wall_clock_seconds": summary["wall_clock_seconds"]})
        require({r["env_id"] for r in test["results"]} == set(ENV_IDS), "Both final test sizes required")
        for env_id, split, max_steps in zip(ENV_IDS, ("6x6", "8x8"), (360, 640)):
            episodes = inputs.csv(run / f"test/final/{env_id}_episodes.csv")
            require((episodes.training_seed == seed).all(), "Test seed identity differs")
            metrics = verify_episodes(episodes, TEST_SEEDS, max_steps, str(run))
            check_values(next(r for r in test["results"] if r["env_id"] == env_id), metrics, str(run))
            records.append({"experiment": "lstm", "training_seed": seed, "split": split, **metrics})
    table = pd.DataFrame(records)
    metrics = ["success_rate", "mean_return", "median_successful_steps", "normalized_training_auc",
               "steps_to_80_percent", "train_seconds", "wall_clock_seconds"]
    paired = []
    rng = np.random.default_rng(20261102)
    for split in ("validation", "6x6", "8x8"):
        for metric in metrics if split == "validation" else metrics[:3]:
            pivot = table[table.split == split].pivot(index="training_seed", columns="experiment", values=metric)
            for control in ("baseline", "improved"):
                values = (pivot.lstm - pivot[control]).dropna().to_numpy()
                interval = np.quantile(rng.choice(values, (20000, len(values))).mean(axis=1), [.025, .975]) if len(values) else [None, None]
                paired.append({"split": split, "metric": metric, "control": control,
                               "n_defined_pairs": len(values), "mean_lstm_minus_control": float(values.mean()) if len(values) else None,
                               "bootstrap_95_low": interval[0], "bootstrap_95_high": interval[1]})
    output_dir.mkdir(parents=True, exist_ok=False)
    table.to_csv(output_dir / "per_seed_metrics.csv", index=False)
    table.groupby(["experiment", "split"])[metrics].agg(["mean", "std", "count"]).to_csv(output_dir / "aggregate_metrics.csv")
    pd.DataFrame(paired).to_csv(output_dir / "paired_summary.csv", index=False)
    write_json(output_dir / "audit.json", {"input_sha256": inputs.hashes, "training_seeds": seeds,
        "weight_verification": "recorded_hash_consistency_only" if records_only else "local_checkpoint_sha256",
        "warnings": ["Checkpoints were not read; recorded hashes agree but weights and inference are unverified."] if records_only else [],
        "reference_mode": "Imported audited summary; historical raw inputs are not revalidated by this command.",
        "interpretation": "Performance compares methods; it does not identify long-term memory necessity. Capacity/optimization differ. Bootstrap resamples training seeds; small-sample and multiple-metric limits apply."})
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--lstm-dir", type=Path, default=ROOT / "results/lstm")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--records-only", action="store_true",
                        help="Validate transferred records without reading checkpoints; audit marks weights unverified")
    args = parser.parse_args()
    print(compare_lstm(args.reference_dir, args.lstm_dir, args.output_dir, records_only=args.records_only))


if __name__ == "__main__":
    main()
