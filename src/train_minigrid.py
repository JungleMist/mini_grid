"""Single-seed PPO experiment with exact budgets and post-update checkpoint validation."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
import yaml
from stable_baselines3.common.logger import configure

from src.environments import ENV_IDS, make_env
from src.algorithms import algorithm_class
from src.evaluate import evaluate_policy
from src.experiment import EXPERIMENTS, ROOT, load_config, runtime_metadata, validate_config, write_json
from src.feature_extractor import MinigridFeaturesExtractor
from src.metrics import episode_metrics, learning_metrics


def train(config, run_name, output_root=ROOT):
    validate_config(config)
    if not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("run-name must be a single directory name")
    torch.set_num_threads(config["torch_threads"])
    torch.use_deterministic_algorithms(True)
    run_dir = output_root / "results" / config["experiment"] / run_name
    checkpoint_dir = output_root / "checkpoints" / config["experiment"] / run_name
    if run_dir.exists() or checkpoint_dir.exists():
        raise FileExistsError("Run already exists; use a new --run-name to preserve evidence")
    run_dir.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    # Archive source/config inputs even when this directory has no Git repository.
    source_files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "configs").glob("*.yaml"))
    source_files += sorted(ROOT.glob("requirements*.txt"))
    for source in source_files:
        dest = run_dir / "source" / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read_bytes())
    write_json(run_dir / "source_hashes.json", {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_files})
    validation_seeds = list(range(config["validation_seed_start"],
                                  config["validation_seed_start"] + config["eval_episodes"]))
    test_seeds = list(range(config["test_seed_start"],
                            config["test_seed_start"] + config["eval_episodes"]))
    write_json(run_dir / "evaluation_seeds.json", {"validation": validation_seeds, "test": test_seeds})
    runtime = runtime_metadata()
    runtime["started_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(run_dir / "runtime.json", runtime)
    (run_dir / "environment.freeze.txt").write_text(
        "\n".join(f"{name}=={version}" for name, version in sorted(runtime["packages"].items()))
        + "\n", encoding="utf-8")
    train_env = make_env(config["env_id"], config["frame_stack"], config["seed"],
                         run_dir / "train.monitor.csv")
    eval_env = make_env(config["env_id"], config["frame_stack"])
    start = time.perf_counter()
    train_seconds, evaluation_seconds, curve = 0.0, 0.0, []
    try:
        recurrent = config["algo"] == "recurrent_ppo"
        model = algorithm_class(config)("CnnLstmPolicy" if recurrent else "CnnPolicy",
                    train_env, seed=config["seed"], device=config["device"],
                    policy_kwargs={
                        **(config["recurrent"] if recurrent else {}),
                        "features_extractor_class": MinigridFeaturesExtractor,
                        "features_extractor_kwargs": {"features_dim": config["features_dim"]},
                        "normalize_images": False,
                        "net_arch": {"pi": [64, 64], "vf": [64, 64]},
                        "ortho_init": True,
                    }, verbose=1, **config["ppo"])
        model.minigrid_config = config
        logger = configure(str(run_dir / "logs"), ["stdout", "csv", "tensorboard"])
        model.set_logger(logger)
        runtime.update(device=str(model.device),
                       policy_parameters=sum(p.numel() for p in model.policy.parameters()),
                       feature_parameters=sum(p.numel() for p in model.policy.features_extractor.parameters()),
                       environment_max_steps=train_env.get_attr("max_steps")[0],
                       observation_shape=list(train_env.observation_space.shape))
        runtime["algorithm"] = config["algo"]
        runtime["recurrent_parameters"] = (sum(p.numel() for name, p in model.policy.named_parameters()
                                               if "lstm" in name) if recurrent else 0)
        runtime["frame_stack_parameter_delta"] = 16 * (3 * config["frame_stack"] - 3) * 2 * 2
        write_json(run_dir / "runtime.json", runtime)
        write_json(run_dir / "status.json", {"status": "running", "environment_steps": 0})
        for target in range(config["eval_interval"], config["total_steps"] + 1,
                            config["eval_interval"]):
            tick = time.perf_counter()
            # Each chunk consists of complete PPO rollouts. Constant LR/clip schedules
            # make repeated learn() equivalent to a continuous run's update schedule.
            model.learn(config["eval_interval"], reset_num_timesteps=(target == config["eval_interval"]),
                        tb_log_name=run_name, log_interval=1)
            train_seconds += time.perf_counter() - tick
            if model.num_timesteps != target:
                raise RuntimeError(f"Expected {target} interactions; got {model.num_timesteps}")
            checkpoint = checkpoint_dir / f"ppo_{target:07d}_steps.zip"
            model.save(checkpoint)
            tick = time.perf_counter()
            rows = evaluate_policy(model, eval_env, validation_seeds)
            evaluation_seconds += time.perf_counter() - tick
            for row in rows:
                row["environment_steps"] = target
                row["training_seed"] = config["seed"]
            pd.DataFrame(rows).to_csv(run_dir / f"validation_{target:07d}_episodes.csv", index=False)
            summary = {"environment_steps": target, **episode_metrics(rows),
                       "train_seconds": train_seconds, "evaluation_seconds": evaluation_seconds,
                       "elapsed_seconds": time.perf_counter() - start}
            curve.append(summary)
            pd.DataFrame(curve).to_csv(run_dir / "validation.csv", index=False)
            for key in ("success_rate", "mean_return"):
                logger.record(f"validation/{key}", summary[key])
            logger.dump(step=target)
            write_json(run_dir / "status.json", {"status": "running", "environment_steps": target})
            print(f"Checkpoint {target}: success rate={summary['success_rate']:.3f}", flush=True)
        # The final artifact is always the budget endpoint, without best-model selection.
        model.save(checkpoint_dir / "final.zip")
        write_json(run_dir / "summary.json", {
            "training_seed": config["seed"], "environment_steps": model.num_timesteps,
            "final_checkpoint": str((checkpoint_dir / "final.zip").resolve()),
            "final_model_sha256": hashlib.sha256((checkpoint_dir / "final.zip").read_bytes()).hexdigest(),
            "final_validation": curve[-1], **learning_metrics(curve),
            "train_seconds": train_seconds, "evaluation_seconds": evaluation_seconds,
            "wall_clock_seconds": time.perf_counter() - start,
        })
        write_json(run_dir / "status.json", {"status": "complete", "environment_steps": model.num_timesteps})
        return run_dir
    except BaseException as exc:
        write_json(run_dir / "status.json", {"status": "failed", "error": repr(exc)})
        raise
    finally:
        train_env.close()
        eval_env.close()
        if "logger" in locals():
            logger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline.yaml")
    parser.add_argument("--env-id", choices=ENV_IDS)
    parser.add_argument("--algo", choices=["ppo", "recurrent_ppo"])
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frame-stack", type=int, choices=[1, 2, 4])
    parser.add_argument("--device")
    parser.add_argument("--eval-interval", type=int)
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--n-steps", type=int, help="Rollout length; smoke testing only")
    parser.add_argument("--batch-size", type=int, help="Minibatch size; smoke testing only")
    parser.add_argument("--run-name")
    args = parser.parse_args()
    config = load_config(args.config)
    for key in ("env_id", "algo", "total_steps", "frame_stack", "device", "eval_interval", "eval_episodes"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    for key in ("n_steps", "batch_size"):
        if getattr(args, key) is not None:
            config["ppo"][key] = getattr(args, key)
    if args.seed < 0 or args.seed not in config["seeds"]:
        parser.error(f"seed must be one of the configured paired training seeds: {config['seeds']}")
    config["seed"] = args.seed
    if config["algo"] == "recurrent_ppo":
        config["experiment"] = "lstm"
    elif config["frame_stack"] in (1, 2, 4):
        config["experiment"] = EXPERIMENTS[config["frame_stack"]]
    try:
        run = train(config, args.run_name or f"seed_{args.seed}")
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Saved run: {run}")


if __name__ == "__main__":
    main()
