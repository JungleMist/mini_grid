"""Plot validation learning curves with training-seed variability, and export a table."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.experiment import ROOT, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    curves, table, seen = [], [], set()
    for run in args.run_dirs:
        config = load_config(run / "config.yaml")
        identity = config["experiment"], config["seed"]
        if identity in seen:
            raise ValueError(f"Duplicate training seed for a group: {identity}")
        seen.add(identity)
        summary = json.loads((run / "summary.json").read_text())
        curve = pd.read_csv(run / "validation.csv")
        curve["experiment"], curve["training_seed"] = identity
        curves.append(curve)
        table.append({"experiment": identity[0], "training_seed": identity[1],
                      "environment_steps": summary["environment_steps"],
                      **summary["final_validation"],
                      **{key: summary[key] for key in ("training_auc", "normalized_training_auc",
                          "auc_start_steps", "auc_end_steps", "steps_to_80_percent")}})
    data = pd.concat(curves, ignore_index=True)
    grids = [tuple(group.environment_steps) for _, group in
             data.groupby(["experiment", "training_seed"])]
    if len(set(grids)) != 1:
        raise ValueError("All compared runs must share the same checkpoint grid and AUC interval")
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for name, group in data.groupby("experiment"):
        grids = [tuple(g.environment_steps) for _, g in group.groupby("training_seed")]
        if len(set(grids)) != 1:
            raise ValueError("Seeds in each group must share the same checkpoint grid")
        stats = group.groupby("environment_steps").success_rate.agg(["mean", "std"])
        line, = ax.plot(stats.index, stats["mean"], marker=".", label=name)
        if group.training_seed.nunique() > 1:
            ax.fill_between(stats.index, (stats["mean"] - stats["std"]).clip(0, 1),
                            (stats["mean"] + stats["std"]).clip(0, 1),
                            color=line.get_color(), alpha=0.18)
        for _, seed_curve in group.groupby("training_seed"):
            ax.plot(seed_curve.environment_steps, seed_curve.success_rate,
                    color=line.get_color(), alpha=0.3, linewidth=0.7)
    ax.axhline(0.8, color="gray", linestyle="--", linewidth=1, label="80% threshold")
    prefix = "Smoke check: " if any(row["environment_steps"] < 1000000 for row in table) else ""
    ax.set(xlabel="Environment steps", ylabel="Validation episode success rate", ylim=(-0.02, 1.02))
    ax.set_title(prefix + "DoorKey-6x6 validation\n"
                 "Mean across training seeds; SD shaded only for groups with ≥2 seeds", fontsize=11)
    ax.legend()
    fig.savefig(args.output_dir / "learning_curves.png", dpi=180)
    fig.savefig(args.output_dir / "learning_curves.pdf")
    plt.close(fig)
    pd.DataFrame(table).to_csv(args.output_dir / "per_seed_validation_metrics.csv", index=False)
    data.to_csv(args.output_dir / "learning_curves.csv", index=False)


if __name__ == "__main__":
    main()
