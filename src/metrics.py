"""Episode summaries and checkpoint sample efficiency; no episode pseudoreplication."""

import numpy as np


def episode_metrics(episodes):
    if not episodes:
        raise ValueError("At least one episode is required")
    successful = [row["steps"] for row in episodes if row["success"]]
    return {
        "episodes": len(episodes),
        "success_rate": float(np.mean([row["success"] for row in episodes])),
        "mean_return": float(np.mean([row["return"] for row in episodes])),
        "median_successful_steps": float(np.median(successful)) if successful else None,
    }


def learning_metrics(checkpoints):
    if not checkpoints:
        raise ValueError("At least one checkpoint is required")
    x = np.asarray([row["environment_steps"] for row in checkpoints], dtype=float)
    y = np.asarray([row["success_rate"] for row in checkpoints], dtype=float)
    if np.any(np.diff(x) <= 0):
        raise ValueError("Checkpoint steps must be strictly increasing")
    auc = float(np.trapezoid(y, x))
    reached = x[y >= 0.8]
    return {
        "auc_start_steps": int(x[0]), "auc_end_steps": int(x[-1]),
        "training_auc": auc,
        "normalized_training_auc": auc / (x[-1] - x[0]) if len(x) > 1 else None,
        "steps_to_80_percent": int(reached[0]) if len(reached) else None,
    }
