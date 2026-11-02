"""Resolve algorithms without requiring the optional recurrent dependency for PPO."""

from stable_baselines3 import PPO


def algorithm_class(config):
    if config["algo"] == "ppo":
        return PPO
    if config["algo"] == "recurrent_ppo":
        try:
            from sb3_contrib import RecurrentPPO
        except ImportError as exc:
            raise ImportError("LSTM requires sb3-contrib==2.7.0; install requirements-lstm.txt") from exc
        return RecurrentPPO
    raise ValueError(f"Unsupported algorithm: {config['algo']}")


def load_model(path, config, device="cpu"):
    model = algorithm_class(config).load(path, device=device)
    if getattr(model, "minigrid_config", None) != config:
        raise ValueError("Model metadata does not match the supplied run config")
    return model
