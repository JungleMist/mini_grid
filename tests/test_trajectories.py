from copy import deepcopy

import numpy as np
import pytest
from minigrid.core.world_object import Door, Goal, Key

from src.environments import ENV_IDS, diagnostic_state, make_env
from src.evaluate import evaluate_policy
from src.trajectories import describe_trajectory, transition_events
from src.visualize import plot_trajectory_cases


def test_diagnostics_capture_goal_before_auto_reset(tmp_path):
    """Create a one-step goal episode; the auto-reset has a different agent position."""
    env = make_env(frame_stack=4, record_diagnostics=True)
    base = env.envs[0].unwrapped
    original_reset = base.reset
    def controlled_reset(*args, **kwargs):
        original_reset(*args, **kwargs)
        base.agent_pos, base.agent_dir = (1, 1), 0
        base.grid.set(1, 1, None)
        base.grid.set(2, 1, Goal())
        return base.gen_obs(), {}
    base.reset = controlled_reset
    class ForwardPolicy:
        def predict(self, obs, deterministic):
            assert deterministic and obs.shape == (1, 12, 7, 7)
            return np.array([2]), None
    try:
        rows = evaluate_policy(ForwardPolicy(), env, [20000, 20001], include_trajectories=True)
        for row in rows:
            assert row["success"]
            assert row["initial_state"]["position"] == [1, 1]
            assert row["trajectory"][-1]["state_after"]["position"] == [2, 1]
            assert row["trajectory"][-1]["events"] == ["reached_goal"]
            assert row["last_completed_stage"] == "reached_goal"
            assert row["repeated_state_visits"] == 0
        assert list(base.agent_pos) == [1, 1]
        selection = plot_trajectory_cases(rows, tmp_path, "goal_cases")
        assert len(selection["selected"]) == 2
        assert selection["available_failures"] == 0
        assert (tmp_path / "goal_cases.png").is_file()
    finally:
        env.close()


@pytest.mark.parametrize("action,carrying,kind,expected", [
    (3, False, "key", ["picked_key"]),
    (3, False, "door", []),
    (5, False, "door", []),
    (5, True, "door", ["unlocked_door", "opened_door"]),
])
def test_events_follow_state_changes(action, carrying, kind, expected):
    env = make_env(record_diagnostics=True)
    try:
        env.reset()
        base = env.envs[0].unwrapped
        base.agent_pos, base.agent_dir = (1, 1), 0
        base.carrying = Key("yellow") if carrying else None
        base.grid.set(2, 1, Key("yellow") if kind == "key" else Door("yellow", is_locked=True))
        before = diagnostic_state(base)
        _, _, _, infos = env.step(np.array([action]))
        assert transition_events(before, infos[0]["diagnostics"]) == expected
    finally:
        env.close()


def test_diagnostics_do_not_change_observations_rewards_or_rng():
    plain = make_env(ENV_IDS[0], frame_stack=4, seed=25)
    recorded = make_env(ENV_IDS[0], frame_stack=4, seed=25, record_diagnostics=True)
    try:
        np.testing.assert_array_equal(plain.reset(), recorded.reset())
        for action in [0, 1, 2, 3, 5] * 3:
            first, second = plain.step(np.array([action])), recorded.step(np.array([action]))
            for a, b in zip(first[:3], second[:3]):
                np.testing.assert_array_equal(a, b)
            assert "diagnostics" not in first[3][0]
            assert "diagnostics" in second[3][0]
    finally:
        plain.close()
        recorded.close()


def test_repeat_counts_and_legacy_trajectories(tmp_path):
    state = {"position": [1, 2], "direction": 0}
    trajectory = [{**deepcopy(state), "state_after": deepcopy(state), "events": []}] * 3
    assert describe_trajectory(trajectory) == {"last_completed_stage": "none", "repeated_state_visits": 3}
    assert plot_trajectory_cases([{"trajectory": []}], tmp_path, "legacy")["missing_diagnostics"] == 1


def test_timeout_diagnostics_keep_final_direction():
    env = make_env(frame_stack=4, record_diagnostics=True)
    base = env.envs[0].unwrapped
    original_reset = base.reset
    def one_step_reset(*args, **kwargs):
        original_reset(*args, **kwargs)
        base.agent_dir, base.max_steps = 0, 1
        return base.gen_obs(), {}
    base.reset = one_step_reset
    class TurnPolicy:
        def predict(self, obs, deterministic):
            return np.array([1]), None
    try:
        row = evaluate_policy(TurnPolicy(), env, [20000], True)[0]
        assert not row["success"] and row["truncated"]
        assert row["trajectory"][-1]["state_after"]["direction"] == 1
        assert base.agent_dir == 0  # environment already auto-reset
        assert row["last_completed_stage"] == "none"
    finally:
        env.close()
