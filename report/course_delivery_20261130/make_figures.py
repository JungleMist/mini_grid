"""Rebuild the vector figures included in the report from the attached data."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parent
COLORS = {"baseline": "#25628C", "improved": "#AA4D21"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                     "axes.labelcolor": "#263444", "text.color": "#263444",
                     "axes.spines.top": False, "axes.spines.right": False})


def validation_figure():
    with (ROOT / "data/validation_primary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.55, 2.06), layout="constrained")
    for axis, group, title in zip(axes, ("baseline", "improved"), ("K = 1  Single frame", "K = 4  Four frames")):
        series = [sorted((r for r in rows if r["experiment"] == group and int(r["training_seed"]) == seed),
                         key=lambda r: int(r["environment_steps"])) for seed in range(3)]
        steps = np.array([int(r["environment_steps"]) / 1000 for r in series[0]])
        success = np.array([[100 * float(r["success_rate"]) for r in seed] for seed in series])
        assert success.shape == (3, 20)
        mean = success.mean(axis=0)
        sd = success.std(axis=0, ddof=1)
        color = COLORS[group]
        axis.fill_between(steps, (mean - sd).clip(0, 100), (mean + sd).clip(0, 100), color=color, alpha=.15)
        for trace, style in zip(success, ("--", "-.", ":")):
            axis.plot(steps, trace, color=color, linewidth=.9, linestyle=style, alpha=.65)
        axis.plot(steps, mean, color=color, linewidth=1.8)
        axis.axhline(80, color="#667481", linewidth=.7, linestyle=(0, (1, 3)))
        axis.set(title=title, xlabel="Training steps (thousands)", xlim=(48, 1012), ylim=(-3, 103),
                 xticks=(50, 250, 500, 750, 1000), yticks=(0, 20, 40, 60, 80, 100))
        axis.grid(axis="y", linewidth=.5, color="#DDE3E9", alpha=.7)
        axis.tick_params(length=2, color="#647280")
    axes[0].set_ylabel("Validation success (%)")
    fig.savefig(ROOT / "figures/validation_primary.pdf")
    plt.close(fig)


def trajectory_figure():
    cases = json.loads((ROOT / "data/paired_8x8_cases.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(6.55, 1.96), layout="constrained")
    object_colors = {2: "#556271", 4: "#F0C386", 5: "#FBEBAD", 8: "#B9DFC6"}
    labels = {4: "D", 5: "K", 8: "G"}
    for axis, row, letter in zip(axes, cases, "ABCD"):
        grid = np.asarray(row["initial_grid"])
        width, height = grid.shape[:2]
        for x in range(width):
            for y in range(height):
                kind = int(grid[x, y, 0])
                axis.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor=object_colors.get(kind, "#F6F8FA"),
                                         edgecolor="#D8E0E8", linewidth=.32))
                if kind in labels:
                    axis.text(x, y-.15, labels[kind], ha="center", va="center", fontsize=6.8, zorder=5)
        xs, ys = np.asarray(row["path"]).T
        color = COLORS[row["experiment"]]
        axis.plot(xs, ys, color=color, linewidth=1.2, alpha=.8)
        axis.scatter(xs[0], ys[0], c="#121B26", s=8, zorder=6)
        if row["success"]:
            axis.scatter(xs[-1], ys[-1], marker="o", facecolors="none", edgecolors=color, s=18, zorder=6)
        else:
            axis.scatter(xs[-1], ys[-1], marker="x", c="#8B1C28", s=18, zorder=6)
        k = 1 if row["experiment"] == "baseline" else 4
        status = "Goal" if row["success"] else "Timeout"
        axis.set(title=f"{letter}   K = {k}\n{status}, {row['steps']} steps",
                 xlim=(-.5, width-.5), ylim=(height-.5, -.5))
        axis.set_aspect("equal")
        axis.set_axis_off()
    fig.savefig(ROOT / "figures/paired_transfer_cases.pdf")
    plt.close(fig)


if __name__ == "__main__":
    validation_figure()
    trajectory_figure()
