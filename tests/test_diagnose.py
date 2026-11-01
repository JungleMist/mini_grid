import numpy as np
import pytest
from minigrid.core.grid import Grid
from minigrid.core.world_object import Door, Goal, Key

from src.diagnose import episode_diagnostics, funnel
from src.environments import make_env
from src.evaluate import evaluate_policy


@pytest.mark.parametrize("actions,expected", [
    ([3, 2, 5, 2, 2, 2], "success"),
    ([3, 2, 5, 5, 5, 5], "before_crossing"),
    ([3, 2, 5, 2, 2, 0], "after_crossing"),
    ([3, 2, 3, 3, 3, 3], "before_opening"),
    ([2, 2, 2, 2, 2, 2], "before_key"),
])
def test_stage_diagnostics_use_events_and_actual_crossing(actions, expected):
    env = make_env(record_diagnostics=True)
    base = env.envs[0].unwrapped
    reset = base.reset

    def corridor_reset(*args, **kwargs):
        reset(*args, **kwargs)
        base.grid = Grid(7, 6)
        base.grid.wall_rect(0, 0, 7, 6)
        base.grid.set(2, 1, Key("yellow"))
        base.grid.set(3, 1, Door("yellow", is_locked=True))
        base.grid.set(5, 1, Goal())
        base.agent_pos, base.agent_dir, base.max_steps = (1, 1), 0, 6
        return base.gen_obs(), {}

    class Policy:
        index = 0

        def predict(self, obs, deterministic):
            action = actions[self.index]
            self.index += 1
            return np.array([action]), None

    base.reset = corridor_reset
    try:
        row = evaluate_policy(Policy(), env, [30000], True)[0]
        result = episode_diagnostics(row)
        assert result["failure_stage"] == expected
        assert result["picked_key"] == (expected != "before_key")
        assert result["opened_door"] == (expected in ("success", "before_crossing", "after_crossing"))
        assert result["crossed_door"] == (expected in ("success", "after_crossing"))
        assert result["door_goal_distance"] == 2
        assert result["start_key_distance"] == 1
        if expected == "before_key":
            assert result["state_unchanged_fraction"] == 1
            assert result["max_full_state_visits"] == 7
    finally:
        env.close()


def test_conditional_rates_preserve_undefined_denominators():
    empty = funnel([])
    assert empty["success_rate"] is None
    assert empty["success_given_cross"] is None
    result = funnel([{"picked_key": True, "opened_door": True, "crossed_door": False,
                      "success": False, "failure_stage": "before_crossing"}])
    assert result["open_given_key"] == 1
    assert result["cross_given_open"] == 0
    assert result["success_given_cross"] is None
