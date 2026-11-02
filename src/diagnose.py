"""Frozen-policy development diagnostics; privileged state is never a policy input."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from minigrid.core.constants import OBJECT_TO_IDX

from src.environments import ENV_IDS, make_env
from src.algorithms import load_model
from src.evaluate import evaluate_policy
from src.experiment import load_config, write_json


def episode_diagnostics(row):
    """DoorKey has a vertical dividing wall; crossing means entering the goal side."""
    grid, initial, trajectory = row["initial_grid"], row["initial_state"], row["trajectory"]
    positions = {}
    for x, column in enumerate(grid):
        for y, cell in enumerate(column):
            for kind in ("key", "goal"):
                if cell[0] == OBJECT_TO_IDX[kind]:
                    positions[kind] = (x, y)
    door_x, door_y = initial["doors"][0]["position"]
    goal_x, goal_y = positions["goal"]
    key_x, key_y = positions["key"]
    goal_side = 1 if goal_x > door_x else -1
    events = {event for step in trajectory for event in step["events"]}
    crossed = any((step["state_after"]["position"][0] - door_x) * goal_side > 0
                  for step in trajectory)
    before = initial
    unchanged = 0
    full_states = [json.dumps(before, sort_keys=True)]
    for step in trajectory:
        after = step["state_after"]
        unchanged += before == after
        full_states.append(json.dumps(after, sort_keys=True))
        before = after
    counts = Counter(full_states)
    return {key: row[key] for key in ("episode_seed", "success", "return", "steps")} | {
        "start_x": initial["position"][0], "start_y": initial["position"][1],
        "start_direction": initial["direction"], "door_x": door_x, "door_y": door_y,
        "key_x": key_x, "key_y": key_y,
        "start_key_distance": abs(initial["position"][0] - key_x)
                              + abs(initial["position"][1] - key_y),
        "door_goal_distance": abs(door_x - goal_x) + abs(door_y - goal_y),
        "picked_key": "picked_key" in events, "opened_door": "opened_door" in events,
        "crossed_door": crossed, "last_completed_stage": row["last_completed_stage"],
        "state_unchanged_actions": unchanged, "state_unchanged_fraction": unchanged / row["steps"],
        "repeated_full_state_visits": len(full_states) - len(counts),
        "max_full_state_visits": max(counts.values()),
        "failure_stage": "success" if row["success"] else
                         "after_crossing" if crossed else
                         "before_crossing" if "opened_door" in events else
                         "before_opening" if "picked_key" in events else "before_key"}


def funnel(rows):
    count = len(rows)
    picked = sum(row["picked_key"] for row in rows)
    opened = sum(row["opened_door"] for row in rows)
    crossed = sum(row["crossed_door"] for row in rows)
    success = sum(row["success"] for row in rows)
    ratio = lambda numerator, denominator: numerator / denominator if denominator else None
    return {"episodes": count, "picked_key": picked, "opened_door": opened,
            "crossed_door": crossed, "successes": success,
            "key_rate": ratio(picked, count), "open_rate": ratio(opened, count),
            "cross_rate": ratio(crossed, count), "success_rate": ratio(success, count),
            "open_given_key": ratio(opened, picked),
            "cross_given_open": ratio(crossed, opened),
            "success_given_cross": ratio(success, crossed),
            "failure_counts": dict(Counter(row["failure_stage"] for row in rows))}


def diagnose(model_path, run_dir, output, seeds):
    config = load_config(Path(run_dir) / "config.yaml")
    protected = set(config["seeds"])
    for start in (config["validation_seed_start"], config["test_seed_start"]):
        protected.update(range(start, start + config["eval_episodes"]))
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0 or protected.intersection(seeds):
        raise ValueError("Development seeds must be unique and disjoint from training/validation/test seeds")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite development evidence: {output}")
    model_path = Path(model_path)
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    training = json.loads((Path(run_dir) / "summary.json").read_text())
    if training.get("final_model_sha256", model_hash) != model_hash:
        raise ValueError("Training summary and final model hash differ")
    historical_test = Path(run_dir) / "test/final/summary.json"
    if historical_test.exists() and json.loads(historical_test.read_text())["model_sha256"] != model_hash:
        raise ValueError("Existing final test and model hash differ")
    torch.set_num_threads(config["torch_threads"])
    model = load_model(model_path, config, device="cpu")
    if getattr(model, "minigrid_config", None) != config or model.num_timesteps != training["environment_steps"]:
        raise ValueError("Model identity/budget differs from training record")
    output.mkdir(parents=True, exist_ok=False)
    tables, summaries, strata, examples = [], [], [], []
    for env_id in ENV_IDS:
        env = make_env(env_id, frame_stack=config["frame_stack"], record_diagnostics=True)
        try:
            episodes = evaluate_policy(model, env, seeds, include_trajectories=True)
        finally:
            env.close()
        rows = [episode_diagnostics(row) | {"env_id": env_id,
                "training_seed": config["seed"], "experiment": config["experiment"]} for row in episodes]
        table = pd.DataFrame(rows)
        table.to_csv(output / f"{env_id}_episodes.csv", index=False)
        tables.extend(rows)
        summaries.append({"env_id": env_id, **funnel(rows)})
        for field in ("door_x", "door_y", "key_x", "key_y", "start_x", "start_y",
                      "start_direction", "start_key_distance", "door_goal_distance"):
            for value, group in table.groupby(field):
                strata.append({"env_id": env_id, "field": field, "value": int(value),
                               **funnel(group.to_dict("records"))})
        # Bounded examples retain actions and exact door/key states for inspection.
        selected = Counter()
        for row, original in zip(rows, episodes):
            stage = row["failure_stage"]
            if selected[stage] < 2:
                examples.append({"env_id": env_id, "diagnostics": row, "episode": original})
                selected[stage] += 1
    pd.DataFrame(strata).to_csv(output / "strata.csv", index=False)
    write_json(output / "examples.json", examples)
    write_json(output / "summary.json", {
        "split": "development", "model_sha256": model_hash,
        "model": str(model_path.resolve()), "training_seed": config["seed"],
        "experiment": config["experiment"], "environment_steps": model.num_timesteps,
        "episode_seeds": seeds, "deterministic": True, "results": summaries,
        "limitations": ["Different seeds do not guarantee unique layouts.",
                        "Full-state repeats exclude frame-stack history; they do not prove policy loops.",
                        "Distances are Manhattan distances, not shortest feasible paths.",
                        "Strata are descriptive; small strata and training-seed variation limit inference."],
        "output_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in output.iterdir() if p.is_file()}})
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=30000)
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    diagnose(args.model, args.run_dir, args.output_dir,
             list(range(args.seed_start, args.seed_start + args.episodes)))
    print(f"Saved development diagnostics: {args.output_dir}")


if __name__ == "__main__":
    main()
