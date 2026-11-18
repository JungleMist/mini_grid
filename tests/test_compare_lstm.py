"""Synthetic evidence checks; these fixtures are not learning results."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.compare import CHECKPOINTS
from src.compare_lstm import compare_lstm
from src.experiment import ROOT, load_config, write_json
from src.metrics import episode_metrics, learning_metrics


def fixture(tmp_path, failed_seed=None):
    reference = tmp_path / "reference"
    rows = []
    metrics = {"success_rate": 1.0, "mean_return": .95, "median_successful_steps": 20.0,
               "normalized_training_auc": 1.0, "steps_to_80_percent": 50000,
               "train_seconds": 1000.0, "wall_clock_seconds": 1100.0}
    for name in ("baseline", "improved"):
        for seed in range(10):
            for split in ("validation", "6x6", "8x8"):
                rows.append({"experiment": name, "training_seed": seed, "split": split, **metrics})
    reference.mkdir()
    pd.DataFrame(rows).to_csv(reference / "per_seed_metrics.csv", index=False)
    write_json(reference / "audit.json", {"training_seeds": list(range(10)), "mode": "final_test_comparison",
        "output_sha256": {"per_seed_metrics.csv": hashlib.sha256((reference / "per_seed_metrics.csv").read_bytes()).hexdigest()},
        "budget": 1000000, "warnings": [], "key_package_versions": {"stable-baselines3": "2.7.0"}})
    for seed in range(10):
        run = tmp_path / f"results/lstm/seed_{seed}"
        run.mkdir(parents=True)
        config = load_config(ROOT / "configs/lstm.yaml")
        config["seed"] = seed
        (run / "config.yaml").write_text(yaml.safe_dump(config))
        write_json(run / "status.json", {"status": "complete", "environment_steps": 1000000})
        write_json(run / "evaluation_seeds.json", {"validation": list(range(10000, 10100)),
                                                   "test": list(range(20000, 20100))})
        write_json(run / "runtime.json", {"packages": {"stable_baselines3": "2.7.0", "sb3_contrib": "2.7.0"},
            "device": "cpu", "observation_shape": [3, 7, 7], "algorithm": "recurrent_ppo",
            "recurrent_parameters": 264192, "policy_parameters": 431288})
        def episodes(start, max_steps):
            success = seed != failed_seed
            return [{"episode": i, "episode_seed": start + i, "training_seed": seed, "success": success,
                "terminated": success, "truncated": not success,
                "steps": 20 if success else max_steps, "return": 1 - .9 * 20 / max_steps if success else 0.0}
                for i in range(100)]
        curve = []
        for step in CHECKPOINTS:
            ep = episodes(10000, 360)
            pd.DataFrame([dict(r, environment_steps=step) for r in ep]).to_csv(run / f"validation_{step:07d}_episodes.csv", index=False)
            curve.append({"environment_steps": step, **episode_metrics(ep),
                          "train_seconds": 1000., "wall_clock_seconds": 1100.})
        pd.DataFrame(curve).to_csv(run / "validation.csv", index=False)
        weight = tmp_path / f"checkpoints/lstm/seed_{seed}/final.zip"
        weight.parent.mkdir(parents=True)
        weight.write_bytes(b"synthetic-model-evidence")
        digest = hashlib.sha256(weight.read_bytes()).hexdigest()
        write_json(run / "summary.json", {"training_seed": seed, "environment_steps": 1000000,
            "final_checkpoint": str(weight), "final_model_sha256": digest, "final_validation": curve[-1],
            "wall_clock_seconds": 1100., **learning_metrics(curve)})
        results = []
        for size, maximum in ((6, 360), (8, 640)):
            env = f"MiniGrid-DoorKey-{size}x{size}-v0"
            ep = episodes(20000, maximum)
            path = run / f"test/final/{env}_episodes.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(ep).to_csv(path, index=False)
            results.append({"env_id": env, **episode_metrics(ep)})
        write_json(run / "test/final/summary.json", {"training_seed": seed, "environment_steps": 1000000,
            "frame_stack": 1, "deterministic": True, "episode_seeds": list(range(20000, 20100)),
            "model_sha256": digest, "results": results})
    return reference, tmp_path / "results/lstm"


def test_three_method_comparison_and_tampered_weights(tmp_path):
    reference, runs = fixture(tmp_path)
    output = compare_lstm(reference, runs, tmp_path / "comparison")
    table = pd.read_csv(output / "per_seed_metrics.csv")
    assert set(table.experiment) == {"baseline", "improved", "lstm"}
    assert len(table) == 90
    assert pd.read_csv(output / "paired_summary.csv").n_defined_pairs.eq(10).all()
    with pytest.raises(FileExistsError):
        compare_lstm(reference, runs, output)
    (tmp_path / "checkpoints/lstm/seed_0/final.zip").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Weight binding"):
        compare_lstm(reference, runs, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_records_only_requires_consistent_recorded_hashes(tmp_path):
    reference, runs = fixture(tmp_path, failed_seed=1)
    for weight in (tmp_path / "checkpoints").rglob("final.zip"):
        weight.unlink()
    output = compare_lstm(reference, runs, tmp_path / "records", records_only=True)
    audit = json.loads((output / "audit.json").read_text())
    assert audit["weight_verification"] == "recorded_hash_consistency_only"
    assert audit["warnings"]
    summary_path = runs / "seed_0/test/final/summary.json"
    summary = json.loads(summary_path.read_text())
    summary["model_sha256"] = "0" * 64
    write_json(summary_path, summary)
    with pytest.raises(ValueError, match="Weight binding"):
        compare_lstm(reference, runs, tmp_path / "rejected", records_only=True)
    assert not (tmp_path / "rejected").exists()


def test_reference_binding_and_architecture(tmp_path):
    reference, runs = fixture(tmp_path)
    output = tmp_path / "comparison"
    config_path = runs / "seed_1/config.yaml"
    config = load_config(config_path)
    config["recurrent"]["lstm_hidden_size"] *= 2
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="architecture differs"):
        compare_lstm(reference, runs, output)
    metrics = reference / "per_seed_metrics.csv"
    metrics.write_bytes(metrics.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Reference metrics hash"):
        compare_lstm(reference, runs, output)
