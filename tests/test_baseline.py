from copy import deepcopy
import hashlib
import json
import random

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
import torch
from stable_baselines3 import PPO

from src.environments import ENV_IDS, make_env
from src.evaluate import evaluate_policy
from src.experiment import ROOT, isolated_evaluation_rng, load_config, validate_config
from src.feature_extractor import MinigridFeaturesExtractor
from src.metrics import episode_metrics, learning_metrics
from src.train_minigrid import train


@pytest.mark.parametrize("env_id", ENV_IDS)
@pytest.mark.parametrize("stack", [1, 4])
def test_symbolic_observation_and_native_reward(env_id, stack):
    raw = gym.make(env_id)
    env = make_env(env_id, stack, seed=123)
    try:
        raw_obs, _ = raw.reset(seed=123)
        obs = env.reset()
        assert obs.shape == (1, 3 * stack, 7, 7)
        np.testing.assert_array_equal(obs[0, -3:], raw_obs["image"].transpose(2, 0, 1))
        assert not obs[0, :-3].any()
        for action in [0, 1, 2, 3, 5]:
            raw_obs, raw_reward, terminated, truncated, _ = raw.step(action)
            obs, rewards, done, _ = env.step(np.array([action]))
            np.testing.assert_array_equal(obs[0, -3:], raw_obs["image"].transpose(2, 0, 1))
            assert rewards[0] == pytest.approx(raw_reward)
            assert done[0] == (terminated or truncated)
    finally:
        raw.close()
        env.close()


class ShortEpisode(gym.Env):
    """Controlled two-step symbolic env to expose frame leakage and termination bugs."""
    def __init__(self, success=False):
        self.observation_space = gym.spaces.Dict({
            "image": gym.spaces.Box(0, 255, (7, 7, 3), dtype=np.uint8)})
        self.action_space = gym.spaces.Discrete(7)
        self.success = success

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return {"image": np.full((7, 7, 3), 1, dtype=np.uint8)}, {}

    def step(self, action):
        self.steps += 1
        done = self.steps == 2
        obs = {"image": np.full((7, 7, 3), self.steps + 1, dtype=np.uint8)}
        return obs, float(done and self.success), done and self.success, done, {}


@pytest.mark.parametrize("success", [True, False])
def test_stack_order_terminal_history_and_reset(monkeypatch, success):
    monkeypatch.setattr(gym, "make", lambda *a, **kw: ShortEpisode(success))
    env = make_env(frame_stack=4)
    try:
        env.reset()
        obs, _, _, _ = env.step(np.array([0]))
        np.testing.assert_array_equal(obs[0, :, 0, 0], [0] * 6 + [1] * 3 + [2] * 3)
        obs, _, dones, infos = env.step(np.array([0]))
        assert dones[0]
        assert infos[0]["is_success"] == success
        assert infos[0]["TimeLimit.truncated"] == (not success)
        np.testing.assert_array_equal(infos[0]["terminal_observation"][:, 0, 0],
                                      [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3)
        np.testing.assert_array_equal(obs[0, :, 0, 0], [0] * 9 + [1] * 3)
        np.testing.assert_array_equal(env.reset()[0, :, 0, 0], [0] * 9 + [1] * 3)
        class ConstantPolicy:
            def predict(self, obs, deterministic):
                assert deterministic
                return np.array([0]), None
        rows = evaluate_policy(ConstantPolicy(), env, [100, 101])
        assert [r["success"] for r in rows] == [success, success]
        assert [r["steps"] for r in rows] == [2, 2]
    finally:
        env.close()


def test_cnn_architecture_and_parameter_delta():
    counts = []
    for stack in (1, 4):
        env = make_env(frame_stack=stack)
        try:
            extractor = MinigridFeaturesExtractor(env.observation_space)
            assert extractor(torch.zeros(2, 3 * stack, 7, 7)).shape == (2, 128)
            counts.append(sum(p.numel() for p in extractor.parameters()))
        finally:
            env.close()
    assert counts[1] - counts[0] == 16 * 9 * 2 * 2
    assert counts[0] == 141744


def test_config_fairness_and_exact_budget():
    baseline = load_config(ROOT / "configs/baseline.yaml")
    improved = load_config(ROOT / "configs/frame_stack.yaml")
    for config in (baseline, improved):
        validate_config(config)
    assert {key for key in baseline if baseline[key] != improved[key]} == {"experiment", "frame_stack"}
    bad = deepcopy(baseline)
    bad["ppo"]["n_steps"] = 2048
    with pytest.raises(ValueError):
        validate_config(bad)
    bad = deepcopy(baseline)
    bad["test_seed_start"] = bad["validation_seed_start"]
    with pytest.raises(ValueError, match="disjoint"):
        validate_config(bad)


def test_metrics_and_unreached_threshold():
    rows = [{"success": False, "return": 0, "steps": 360}]
    assert episode_metrics(rows)["median_successful_steps"] is None
    curve = [{"environment_steps": 50000, "success_rate": 0.2},
             {"environment_steps": 100000, "success_rate": 0.8}]
    stats = learning_metrics(curve)
    assert stats["training_auc"] == pytest.approx(25000)
    assert stats["normalized_training_auc"] == pytest.approx(0.5)
    assert stats["steps_to_80_percent"] == 100000
    assert learning_metrics(curve[:1])["steps_to_80_percent"] is None


def test_evaluation_preserves_global_rng():
    random.seed(4)
    np.random.seed(4)
    torch.manual_seed(4)
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    with isolated_evaluation_rng():
        random.random()
        np.random.rand()
        torch.rand(1)
    assert random.getstate() == states[0]
    np.testing.assert_array_equal(np.random.get_state()[1], states[1][1])
    assert torch.equal(torch.get_rng_state(), states[2])


@pytest.mark.parametrize("stack,experiment", [(1, "baseline"), (4, "improved")])
def test_training_checkpoint_roundtrip_and_transfer(tmp_path, stack, experiment):
    config = load_config(ROOT / "configs/baseline.yaml")
    config.update(frame_stack=stack, experiment=experiment)
    config.update(seed=0, total_steps=32, eval_interval=16, eval_episodes=2)
    config["ppo"].update(n_steps=8, batch_size=4, n_epochs=1)
    run = train(config, "smoke", tmp_path)
    checkpoints = tmp_path / "checkpoints" / experiment / "smoke"
    assert len(list(checkpoints.glob("ppo_*_steps.zip"))) == 2
    assert list(pd.read_csv(run / "validation.csv").environment_steps) == [16, 32]
    model = PPO.load(checkpoints / "final.zip", device="cpu")
    assert model.num_timesteps == 32
    assert model.policy.normalize_images is False
    assert model.minigrid_config == config
    assert model.observation_space.shape == (3 * stack, 7, 7)
    runtime = json.loads((run / "runtime.json").read_text())
    assert runtime["policy_parameters"] == 167096 + (576 if stack == 4 else 0)
    assert runtime["frame_stack_parameter_delta"] == (576 if stack == 4 else 0)
    assert json.loads((run / "summary.json").read_text())["final_model_sha256"] == hashlib.sha256(
        (checkpoints / "final.zip").read_bytes()).hexdigest()
    for env_id in ENV_IDS:
        env = make_env(env_id, frame_stack=stack)
        try:
            first = evaluate_policy(model, env, [20000])
            second = evaluate_policy(model, env, [20000])
            assert first == second
            assert model.observation_space == env.observation_space
        finally:
            env.close()
    assert (run / "source/src/feature_extractor.py").is_file()
    with pytest.raises(FileExistsError):
        train(config, "smoke", tmp_path)


def test_config_rejects_conflicting_experiment():
    config = load_config(ROOT / "configs/frame_stack.yaml")
    config["frame_stack"] = 1
    with pytest.raises(ValueError, match="conflicts"):
        validate_config(config)


@pytest.mark.parametrize("stack,experiment", [(1, "baseline"), (2, "ablation_k2"), (4, "improved")])
def test_cli_names_follow_effective_stack(monkeypatch, stack, experiment):
    import importlib
    module = importlib.import_module("src.train_minigrid")
    captured = {}
    def fake_train(config, run_name):
        captured.update(config)
        return ROOT / "results" / config["experiment"] / run_name
    monkeypatch.setattr(module, "train", fake_train)
    monkeypatch.setattr("sys.argv", ["train_minigrid.py", "--config", str(ROOT / "configs/frame_stack.yaml"),
                                     "--frame-stack", str(stack)])
    module.main()
    assert captured["experiment"] == experiment


def test_stack_slides_past_full_history():
    raw = gym.make(ENV_IDS[0])
    env = make_env(frame_stack=4, seed=123)
    try:
        first, _ = raw.reset(seed=123)
        env.reset()
        history = [np.zeros((3, 7, 7), dtype=np.uint8)] * 3 + [first["image"].transpose(2, 0, 1)]
        for action in [0, 1, 2, 0, 1, 2, 0, 1]:
            obs, _, _, _ = env.step(np.array([action]))
            raw_obs, _, _, _, _ = raw.step(action)
            history = history[1:] + [raw_obs["image"].transpose(2, 0, 1)]
            np.testing.assert_array_equal(obs[0], np.concatenate(history, axis=0))
    finally:
        raw.close()
        env.close()
