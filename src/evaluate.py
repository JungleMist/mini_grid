"""Fixed-seed, deterministic evaluation. CLI only loads a saved model, never learns."""

import argparse
import hashlib
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from stable_baselines3 import PPO

from src.environments import ENV_IDS, make_env
from src.experiment import isolated_evaluation_rng, load_config, write_json
from src.metrics import episode_metrics


def evaluate_policy(model, env, episode_seeds, include_trajectories=False):
    if env.num_envs != 1:
        raise ValueError("Fixed episode evaluation requires exactly one environment")
    rows = []
    with isolated_evaluation_rng():
        for index, seed in enumerate(episode_seeds):
            env.seed(int(seed))
            obs = env.reset()
            episode_return, steps, trajectory = 0.0, 0, []
            while True:
                action, _ = model.predict(obs, deterministic=True)
                if include_trajectories:
                    base = env.envs[0].unwrapped
                    trajectory.append({"step": steps, "position": list(map(int, base.agent_pos)),
                                       "direction": int(base.agent_dir), "action": int(action[0])})
                obs, rewards, dones, infos = env.step(action)
                episode_return += float(rewards[0])
                steps += 1
                if dones[0]:
                    info = infos[0]
                    row = {"episode": index, "episode_seed": int(seed),
                           "success": bool(info["is_success"]), "return": episode_return,
                           "steps": steps, "terminated": bool(info["terminated"]),
                           "truncated": bool(info["truncated"])}
                    if include_trajectories:
                        row["trajectory"] = trajectory
                    rows.append(row)
                    break
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Training result directory containing config.yaml")
    parser.add_argument("--env-id", choices=ENV_IDS, action="append",
                        help="Repeat to evaluate both sizes (default: both)")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--trajectories", action="store_true")
    args = parser.parse_args()
    config = load_config(args.run_dir / "config.yaml")
    episodes = config["eval_episodes"] if args.episodes is None else args.episodes
    seed_start = config["test_seed_start"] if args.seed_start is None else args.seed_start
    if episodes <= 0 or seed_start < 0:
        parser.error("episodes must be positive and seed-start nonnegative")
    seeds = list(range(seed_start, seed_start + episodes))
    validation = set(range(config["validation_seed_start"],
                           config["validation_seed_start"] + config["eval_episodes"]))
    if validation.intersection(seeds) or set(config["seeds"]).intersection(seeds):
        parser.error("Test seeds must be disjoint from training and validation seeds")
    output = args.output_dir or args.run_dir / "test" / args.model.stem
    torch.set_num_threads(config["torch_threads"])
    model = PPO.load(args.model, device=args.device)
    if getattr(model, "minigrid_config", None) != config:
        raise ValueError("Model metadata does not match the supplied run config")
    output.mkdir(parents=True, exist_ok=False)
    summaries = []
    for env_id in dict.fromkeys(args.env_id or ENV_IDS):
        env = make_env(env_id, frame_stack=config["frame_stack"])
        try:
            if env.observation_space != model.observation_space:
                raise ValueError("Model and evaluation observation spaces differ")
            max_steps = env.get_attr("max_steps")[0]
            rows = evaluate_policy(model, env, seeds, args.trajectories)
        finally:
            env.close()
        table = [{k: v for k, v in row.items() if k != "trajectory"} for row in rows]
        pd.DataFrame(table).to_csv(output / f"{env_id}_episodes.csv", index=False)
        if args.trajectories:
            write_json(output / f"{env_id}_trajectories.json", rows)
        summaries.append({"env_id": env_id, "environment_max_steps": max_steps,
                          "evaluation_environment_steps": sum(row["steps"] for row in rows),
                          **episode_metrics(rows)})
    write_json(output / "summary.json", {
        "model": str(args.model.resolve()),
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "environment_steps": model.num_timesteps, "training_seed": config["seed"],
        "frame_stack": config["frame_stack"], "deterministic": True,
        "episode_seeds": seeds, "results": summaries,
    })
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
