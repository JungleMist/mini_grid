"""Configuration, run metadata and reproducibility helpers."""

from contextlib import contextmanager
from copy import deepcopy
from importlib import metadata
import json
from pathlib import Path
import platform
import random
import subprocess
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {1: "baseline", 2: "ablation_k2", 4: "improved"}


def load_config(path):
    with Path(path).open(encoding="utf-8") as handle:
        return deepcopy(yaml.safe_load(handle))


def validate_config(config):
    seeds = config["seeds"]
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or seed < 0 for seed in seeds)):
        raise ValueError("seeds must be a nonempty list of distinct nonnegative integers")
    if config["env_id"] != "MiniGrid-DoorKey-6x6-v0":
        raise ValueError("The controlled experiment trains only on DoorKey-6x6; 8x8 is evaluation-only")
    if config["device"] == "mps":
        raise ValueError("Use cpu or cuda: this experiment's RNG isolation does not cover MPS")
    if config["frame_stack"] not in (1, 2, 4):
        raise ValueError("frame_stack must be 1, 2 or 4")
    recurrent = config["algo"] == "recurrent_ppo"
    expected_experiment = "lstm" if recurrent else EXPERIMENTS[config["frame_stack"]]
    if config["experiment"] != expected_experiment:
        raise ValueError("experiment name conflicts with frame_stack")
    if recurrent:
        if config["frame_stack"] != 1:
            raise ValueError("The LSTM experiment uses single-frame observations")
        recurrent_config = config.get("recurrent", {})
        if set(recurrent_config) != {"lstm_hidden_size", "n_lstm_layers", "shared_lstm", "enable_critic_lstm"}:
            raise ValueError("LSTM requires explicit hidden size, layers, sharing and critic settings")
        if any(type(recurrent_config[key]) is not int or recurrent_config[key] <= 0
               for key in ("lstm_hidden_size", "n_lstm_layers")):
            raise ValueError("LSTM hidden size and layers must be positive integers")
        if (recurrent_config["shared_lstm"] is not False
                or recurrent_config["enable_critic_lstm"] is not True):
            raise ValueError("Use separate actor and critic LSTMs for this experiment")
    for key in ("total_steps", "eval_interval", "eval_episodes", "torch_threads"):
        value = config[key]
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    ppo = config["ppo"]
    if ppo["n_steps"] < 2 or ppo["batch_size"] < 2:
        raise ValueError("PPO rollout and minibatch sizes must be >= 2")
    if ppo["n_steps"] % ppo["batch_size"]:
        raise ValueError("batch_size must divide n_steps for this single-env experiment")
    if config["total_steps"] % config["eval_interval"]:
        raise ValueError("total_steps must be divisible by eval_interval")
    if config["eval_interval"] % ppo["n_steps"]:
        raise ValueError("eval_interval must be divisible by n_steps; no budget overshoot")
    validation = set(range(config["validation_seed_start"],
                           config["validation_seed_start"] + config["eval_episodes"]))
    test = set(range(config["test_seed_start"],
                     config["test_seed_start"] + config["eval_episodes"]))
    if validation & test or (validation | test) & set(config["seeds"]):
        raise ValueError("Training seeds, validation seeds and test seeds must be disjoint")
    if config["algo"] not in ("ppo", "recurrent_ppo"):
        raise ValueError("Only PPO and RecurrentPPO are supported")
    if not isinstance(ppo["learning_rate"], (int, float)) or not isinstance(ppo["clip_range"], (int, float)):
        raise ValueError("Segmented learning requires constant learning_rate and clip_range")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
                         + "\n", encoding="utf-8")
    temporary.replace(path)


def runtime_metadata():
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
            text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision = None
    return {
        "python": sys.version, "platform": platform.platform(),
        "processor": platform.processor(), "git_revision": revision,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "mps_available": torch.backends.mps.is_available(),
        "packages": {dist.metadata["Name"]: dist.version for dist in metadata.distributions()},
    }


@contextmanager
def isolated_evaluation_rng():
    """Evaluation frequency must not change subsequent training random draws."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng():
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
