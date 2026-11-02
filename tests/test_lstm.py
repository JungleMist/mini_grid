from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("sb3_contrib")

from src.algorithms import load_model
from src.environments import make_env
from src.evaluate import evaluate_policy
from src.experiment import ROOT, load_config, validate_config
from src.train_minigrid import train
from src.diagnose import diagnose


def test_recurrent_evaluation_carries_state_and_resets_each_episode():
    env = make_env()
    base = env.envs[0].unwrapped
    base.max_steps = 3

    class MemoryPolicy:
        policy = SimpleNamespace(lstm_actor=True)
        calls = []

        def predict(self, obs, state, episode_start, deterministic):
            self.calls.append((state, episode_start.copy()))
            return np.array([0]), (0 if state is None else state) + 1

    policy = MemoryPolicy()
    try:
        evaluate_policy(policy, env, [30000, 30001])
        assert len(policy.calls) == 6
        for offset in (0, 3):
            assert policy.calls[offset][0] is None
            assert policy.calls[offset][1].tolist() == [True]
            assert policy.calls[offset + 1][0] == 1
            assert policy.calls[offset + 1][1].tolist() == [False]
            assert policy.calls[offset + 2][0] == 2
    finally:
        env.close()


def test_lstm_config_preserves_controls_and_rejects_stacking():
    config = load_config(ROOT / "configs/lstm.yaml")
    baseline = load_config(ROOT / "configs/extension_baseline.yaml")
    validate_config(config)
    assert {k: v for k, v in config.items() if k not in ("experiment", "algo", "recurrent")} == {
        k: v for k, v in baseline.items() if k not in ("experiment", "algo", "recurrent")}
    config["frame_stack"] = 4
    with pytest.raises(ValueError, match="single-frame"):
        validate_config(config)


def test_lstm_smoke_exact_budget_load_and_isolated_validation(tmp_path):
    config = load_config(ROOT / "configs/lstm.yaml")
    config.update(seed=0, total_steps=64, eval_interval=32, eval_episodes=1)
    config["ppo"].update(n_steps=32, batch_size=16, n_epochs=1)
    run = train(config, "smoke_lstm", tmp_path)
    model_path = tmp_path / "checkpoints/lstm/smoke_lstm/final.zip"
    model = load_model(model_path, config)
    assert model.num_timesteps == 64
    assert hasattr(model.policy, "lstm_actor")
    assert json.loads((run / "runtime.json").read_text())["recurrent_parameters"] > 0
    assert pd.read_csv(run / "validation.csv").environment_steps.tolist() == [32, 64]
    # predict() must not overwrite the rollout collector's recurrent states.
    env = make_env()
    try:
        previous = deepcopy(model._last_lstm_states)
        torch_state = torch.get_rng_state().clone()
        a = evaluate_policy(model, env, [30000])
        b = evaluate_policy(model, env, [30000])
        assert a == b
        assert torch.equal(torch_state, torch.get_rng_state())
        for before, after in zip(previous, model._last_lstm_states):
            for x, y in zip(before, after):
                assert torch.equal(x, y)
    finally:
        env.close()
    diagnose(model_path, run, tmp_path / "diagnostics", [30000])
    assert (tmp_path / "diagnostics/summary.json").is_file()
    # Changing validation frequency must not reset the training LSTM or consume RNG.
    continuous = deepcopy(config)
    continuous["eval_interval"] = 64
    train(continuous, "continuous", tmp_path)
    other = load_model(tmp_path / "checkpoints/lstm/continuous/final.zip", continuous)
    for name, tensor in model.policy.state_dict().items():
        assert torch.equal(tensor, other.policy.state_dict()[name]), name
