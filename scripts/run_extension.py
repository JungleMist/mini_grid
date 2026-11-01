"""Run the preregistered 10-seed extension in an isolated project snapshot."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml

from src.experiment import load_config, write_json

GROUPS = ("baseline", "improved")


def command(arguments, log):
    with log.open("x") as handle:
        subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT,
                       stdout=handle, stderr=subprocess.STDOUT, check=True)


def diagnostic(group, seed, model, run):
    command(["src/diagnose.py", "--model", model, "--run-dir", run,
             "--output-dir", ROOT / f"results/development/{group}/seed_{seed}"],
            ROOT / f"logs/development_{group}_{seed}.log")


def train_one(group, seed):
    run = ROOT / f"results/{group}/seed_{seed}"
    model = ROOT / f"checkpoints/{group}/seed_{seed}/final.zip"
    command(["src/train_minigrid.py", "--config", f"configs/extension_{group}.yaml",
             "--seed", seed, "--run-name", f"seed_{seed}"], ROOT / f"logs/train_{group}_{seed}.log")
    command(["src/evaluate.py", "--model", model, "--run-dir", run, "--trajectories"],
            ROOT / f"logs/test_{group}_{seed}.log")
    diagnostic(group, seed, model, run)
    return {"group": group, "seed": seed, "status": "complete"}


def aggregate_development(seeds, label):
    output = ROOT / f"results/analysis/development_{label}"
    output.mkdir(parents=True, exist_ok=False)
    rows, strata, bindings = [], [], []
    for group in GROUPS:
        for seed in seeds:
            path = ROOT / f"results/development/{group}/seed_{seed}"
            summary = json.loads((path / "summary.json").read_text())
            if summary["episode_seeds"] != list(range(30000, 30200)):
                raise ValueError("Development seed lists differ")
            for filename, expected in summary["output_sha256"].items():
                if hashlib.sha256((path / filename).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Development evidence changed: {path / filename}")
            bindings.append({"group": group, "seed": seed, "model_sha256": summary["model_sha256"],
                             "summary_sha256": hashlib.sha256((path / "summary.json").read_bytes()).hexdigest()})
            rows.extend({"experiment": group, "training_seed": seed,
                         **{k: v for k, v in result.items() if k != "failure_counts"}}
                        for result in summary["results"])
            strata.append(pd.read_csv(path / "strata.csv").assign(experiment=group, training_seed=seed))
    table = pd.DataFrame(rows)
    table.to_csv(output / "per_seed_funnel.csv", index=False)
    pd.concat(strata, ignore_index=True).to_csv(output / "per_seed_strata.csv", index=False)
    rates = ["key_rate", "open_rate", "cross_rate", "success_rate",
             "open_given_key", "cross_given_open", "success_given_cross"]
    table.groupby(["experiment", "env_id"])[rates].agg(["mean", "std", "count"]).to_csv(output / "aggregate_funnel.csv")
    pairs = []
    for (env_id, seed), frame in table.groupby(["env_id", "training_seed"]):
        pair = frame.set_index("experiment")
        for metric in rates:
            pairs.append({"env_id": env_id, "training_seed": int(seed), "metric": metric,
                          "delta": pair.loc["improved", metric] - pair.loc["baseline", metric]})
    pd.DataFrame(pairs).to_csv(output / "paired_differences.csv", index=False)
    write_json(output / "audit.json", {"split": "development", "training_seeds": list(seeds),
               "models": bindings, "interpretation": "Means/SD use training seeds, not pooled episodes; undefined conditional rates remain missing."})


def compare(seeds, label):
    command(["src/compare.py", "--training-seeds", *seeds,
             "--output-dir", ROOT / f"results/analysis/comparison_{label}"], ROOT / f"logs/compare_{label}.log")
    # Seed-level percentile bootstrap describes uncertainty; never resample episodes as runs.
    path = ROOT / f"results/analysis/comparison_{label}"
    paired = pd.read_csv(path / "paired_differences.csv")
    intervals = []
    rng = np.random.default_rng(20261101)
    for (split, metric), frame in paired.groupby(["split", "metric"]):
        values = frame.delta.dropna().to_numpy()
        if not len(values):
            continue
        draws = rng.choice(values, size=(20000, len(values)), replace=True).mean(axis=1)
        low, high = np.quantile(draws, [.025, .975])
        intervals.append({"split": split, "metric": metric, "n_pairs": len(values),
                          "mean_delta": values.mean(), "bootstrap_95_low": low, "bootstrap_95_high": high})
    pd.DataFrame(intervals).to_csv(path / "paired_bootstrap_intervals.csv", index=False)
    write_json(path / "bootstrap_method.json", {"unit": "paired training seed", "draws": 20000,
               "rng_seed": 20261101, "method": "percentile", "caveat": "Exploratory intervals; small-seed coverage is limited; multiple metrics are not adjusted."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, required=True)
    args = parser.parse_args()
    legacy = args.legacy_root.resolve()
    if ROOT == legacy:
        parser.error("Run from an isolated source snapshot, not the historical project root")
    for name in ("logs", "results", "checkpoints"):
        if (ROOT / name).exists():
            raise FileExistsError(f"Refusing to reuse campaign directory: {ROOT / name}")
    # Preflight all historical evidence before creating any run.
    for group in GROUPS:
        for seed in range(3):
            for path in (legacy / f"checkpoints/{group}/seed_{seed}/final.zip",
                         legacy / f"results/{group}/seed_{seed}/test/final/summary.json"):
                if not path.is_file():
                    raise FileNotFoundError(path)
    (ROOT / "logs").mkdir()
    for group in GROUPS:
        for category in ("results", "checkpoints"):
            (ROOT / category / group).mkdir(parents=True)
            for seed in range(3):
                (ROOT / category / group / f"seed_{seed}").symlink_to(
                    legacy / category / group / f"seed_{seed}", target_is_directory=True)
    manifest = {"status": "running", "training_seeds": list(range(10)), "new_seeds": list(range(3, 10)),
                "budget_per_run": 1000000, "development_seeds": list(range(30000, 30200)),
                "historical_test_seeds": list(range(20000, 20100)),
                "reserved_final_seeds_not_evaluated": list(range(40000, 40500)),
                "stages": ["legacy_development", "seeds_3_to_5", "seeds_6_to_9"],
                "max_parallel_training": 2, "legacy_root": str(legacy), "jobs": [],
                "interpretation": "Extension is confirmatory for seed robustness under the existing test protocol; development diagnostics are exploratory. Historical and new cohorts are reported separately.",
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for folder in ("src", "scripts", "configs")
                                  for p in (ROOT / folder).rglob("*") if p.is_file() and p.suffix in (".py", ".yaml")}}
    write_json(ROOT / "manifest.json", manifest)
    try:
        for group in GROUPS:
            for seed in range(3):
                diagnostic(group, seed, legacy / f"checkpoints/{group}/seed_{seed}/final.zip",
                           legacy / f"results/{group}/seed_{seed}")
        aggregate_development(range(3), "legacy3")
        # A failed run is preserved; other assigned runs still finish. Never auto-resume PPO.
        for start, end in ((3, 6), (6, 10)):
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks = {pool.submit(train_one, group, seed): (group, seed)
                         for seed in range(start, end) for group in GROUPS}
                for future in as_completed(tasks):
                    group, seed = tasks[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = {"group": group, "seed": seed, "status": "failed", "error": repr(exc)}
                    manifest["jobs"].append(result)
                    write_json(ROOT / "manifest.json", manifest)
            if any(job["status"] == "failed" for job in manifest["jobs"]):
                raise RuntimeError("One or more jobs failed; inspect logs and preserve incomplete evidence")
            compare(range(start, end), f"new_{start}_{end - 1}")
            compare(range(end), f"cumulative{end}")
            aggregate_development(range(start, end), f"new_{start}_{end - 1}")
            aggregate_development(range(end), f"cumulative{end}")
        compare(range(3, 10), "extension7")
        aggregate_development(range(3, 10), "extension7")
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write_json(ROOT / "manifest.json", manifest)


if __name__ == "__main__":
    main()
