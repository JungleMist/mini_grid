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
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from src.experiment import ROOT, load_config


def save_figure(fig, output_dir, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(Path(output_dir) / f"{stem}.{suffix}", dpi=180)
    plt.close(fig)


def plot_comparison(curves, per_seed, output_dir):
    """Plot seed-level variation; episode samples are never independent runs."""
    colors = {"baseline": "#3569a8", "improved": "#c86428"}
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for name, group in curves.groupby("experiment"):
        stats = group.groupby("environment_steps").success_rate.agg(["mean", "std"])
        ax.plot(stats.index, stats["mean"], color=colors[name], label=name)
        ax.fill_between(stats.index, (stats["mean"] - stats["std"]).clip(0, 1),
                        (stats["mean"] + stats["std"]).clip(0, 1), color=colors[name], alpha=.18)
        for _, seed_curve in group.groupby("training_seed"):
            ax.plot(seed_curve.environment_steps, seed_curve.success_rate,
                    color=colors[name], alpha=.3, linewidth=.8)
    ax.axhline(.8, color="gray", linestyle="--", label="80% threshold")
    ax.set(xlabel="Environment steps", ylabel="Validation success rate", ylim=(-.02, 1.02),
           title="DoorKey-6x6: mean ± sample SD over 3 training seeds")
    ax.legend()
    save_figure(fig, output_dir, "learning_curves")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    validation = per_seed[per_seed.split == "validation"]
    for offset, name in enumerate(("baseline", "improved")):
        group = validation[validation.experiment == name].sort_values("training_seed")
        for _, row in group.iterrows():
            y = row.training_seed + (offset - .5) * .15
            reached = pd.notna(row.steps_to_80_percent)
            ax.scatter(row.steps_to_80_percent if reached else 1050000, y,
                       color=colors[name], marker="o" if reached else "x",
                       label=name if row.training_seed == 0 else None)
    ax.axvline(1000000, color="gray", linestyle=":")
    ax.set(xlabel="First checkpoint ≥80% (× beyond budget = not reached)", ylabel="Training seed",
           yticks=[0, 1, 2], xlim=(0, 1120000), title="Sample efficiency on fixed validation episodes")
    ax.legend()
    save_figure(fig, output_dir, "steps_to_80_percent")

    test = per_seed[per_seed.split != "validation"]
    if test.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained", sharey=True)
    for ax, split in zip(axes, ("6x6", "8x8")):
        group = test[test.split == split]
        paired = group.pivot(index="training_seed", columns="experiment", values="success_rate")
        for seed, row in paired.iterrows():
            xs = np.array([0, 1]) + (seed - 1) * .055
            ax.plot(xs, [row.baseline, row.improved], color="gray", alpha=.45, linewidth=.8)
            ax.scatter(xs, [row.baseline, row.improved], c=[colors["baseline"], colors["improved"]])
        for x, name in enumerate(("baseline", "improved")):
            values = group[group.experiment == name].success_rate
            ax.errorbar(x, values.mean(), yerr=values.std(ddof=1), color="black", fmt="_", capsize=5)
        ax.set(title=f"DoorKey-{split}", xticks=[0, 1], xticklabels=["baseline", "improved"],
               ylim=(-.05, 1.05))
    axes[0].set_ylabel("Final test success rate (mean ± sample SD)")
    spread = test.groupby(["split", "experiment"]).success_rate.agg(["mean", "std"])
    axes[0].set_ylim(min(-.05, float((spread["mean"] - spread["std"]).min()) - .02),
                     max(1.05, float((spread["mean"] + spread["std"]).max()) + .02))
    save_figure(fig, output_dir, "final_success_rates")


def plot_trajectory_cases(rows, output_dir, stem):
    """Select at most two successes and failures, ordered by training/episode seed."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eligible = [r for r in rows if r.get("trajectory_schema_version") == 2 and r.get("initial_grid")
                and r.get("trajectory") and "state_after" in r["trajectory"][-1]]
    ordered = sorted(eligible, key=lambda r: (r.get("training_seed", 0), r["episode_seed"]))
    chosen = [r for success in (True, False) for r in
              [r for r in ordered if r["success"] == success][:2]]
    result = {"selected": [{k: row.get(k) for k in
                           ("training_seed", "episode_seed", "success", "last_completed_stage",
                            "repeated_state_visits")} for row in chosen],
              "available_successes": sum(bool(r["success"]) for r in eligible),
              "available_failures": sum(not r["success"] for r in eligible),
              "missing_diagnostics": len(rows) - len(eligible)}
    if not chosen:
        return result
    fig, axes = plt.subplots(2, 2, figsize=(10, 10), layout="constrained")
    for ax in axes.flat:
        ax.set_visible(False)
    # Reserve top row for successes, bottom row for failures even if one class is absent.
    for success, axis_row in ((True, 0), (False, 1)):
        selected = [r for r in chosen if r["success"] == success]
        for column in range(2):
            ax = axes[axis_row, column]
            ax.set_visible(True)
            if column >= len(selected):
                ax.text(.5, .5, f"No additional {'success' if success else 'failure'} case",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue
            row = selected[column]
            grid = np.asarray(row["initial_grid"])
            width, height = grid.shape[:2]
            for x in range(width):
                for y in range(height):
                    kind, _, state = grid[x, y]
                    color = {2: "#59636b", 4: "#e6bc72", 5: "#fff1b8", 8: "#98d6a4"}.get(int(kind), "#f8f8f4")
                    ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor=color,
                                           edgecolor="#dddddd", linewidth=.5))
                    label = {4: "D*" if state == 2 else "D", 5: "K", 8: "G"}.get(int(kind))
                    if label:
                        ax.text(x, y, label, ha="center", va="center", fontsize=10)
            points = [step["position"] for step in row["trajectory"]]
            points.append(row["trajectory"][-1]["state_after"]["position"])
            xs, ys = np.asarray(points).T
            ax.plot(xs, ys, color="#3569a8", linewidth=1.5, alpha=.7)
            ax.scatter(xs[0], ys[0], marker="o", color="#3569a8", label="start", zorder=4)
            ax.scatter(xs[-1], ys[-1], marker="x", color="#bd412e", label="end", zorder=4)
            for step in row["trajectory"]:
                if step["events"]:
                    x, y = step["state_after"]["position"]
                    ax.annotate(f"{step['step']+1}: {', '.join(step['events'])}", (x, y),
                                xytext=(4, 8), textcoords="offset points", fontsize=6,
                                bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none"})
            ax.set(xlim=(-.5, width-.5), ylim=(height-.5, -.5), aspect="equal",
                   xticks=range(width), yticks=range(height))
            ax.set_title(f"{'Success' if success else 'Failure'} · train {row.get('training_seed', '?')} · episode {row['episode_seed']}\n"
                         f"{row['steps']} steps · stage {row.get('last_completed_stage', '?')}\n"
                         f"Repeated state visits: {row.get('repeated_state_visits', '?')}", fontsize=9)
            ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(stem + "\nK = initial key; D* = initial locked door; G = goal; paths include rotations", fontsize=11)
    save_figure(fig, output_dir, stem)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--run-dirs", nargs="+", type=Path)
    inputs.add_argument("--trajectory-files", nargs="+", type=Path,
                        help="Render recorded diagnostic trajectories, including smoke runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.trajectory_files:
        for index, path in enumerate(args.trajectory_files):
            rows = json.loads(path.read_text(encoding="utf-8"))
            result = plot_trajectory_cases(rows, args.output_dir, f"{index}_{path.stem}")
            (args.output_dir / f"{index}_{path.stem}_cases.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return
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
