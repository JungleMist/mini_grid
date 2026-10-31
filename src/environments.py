"""One observation pipeline shared by training, validation and transfer evaluation."""

from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401 -- register environments
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage

ENV_IDS = ("MiniGrid-DoorKey-6x6-v0", "MiniGrid-DoorKey-8x8-v0")


def diagnostic_state(env):
    """Privileged state for offline analysis only; never part of observations."""
    base = env.unwrapped
    doors = []
    for x in range(base.width):
        for y in range(base.height):
            cell = base.grid.get(x, y)
            if cell is not None and cell.type == "door":
                doors.append({"position": [x, y], "is_locked": bool(cell.is_locked),
                              "is_open": bool(cell.is_open)})
    carrying = base.carrying
    return {"position": list(map(int, base.agent_pos)), "direction": int(base.agent_dir),
            "carrying": None if carrying is None else
            {"type": carrying.type, "color": carrying.color}, "doors": doors}


class EpisodeOutcome(gym.Wrapper):
    """Record native termination without modifying observations or rewards."""

    def __init__(self, env, record_diagnostics=False):
        super().__init__(env)
        self.record_diagnostics = record_diagnostics

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.record_diagnostics:
            # Capture BEFORE DummyVecEnv auto-resets, including the final position.
            info = dict(info, diagnostics=diagnostic_state(self))
        if terminated or truncated:
            # DoorKey only rewards reaching the goal (also valid on the last step).
            info = dict(info, is_success=bool(terminated and reward > 0),
                        terminated=bool(terminated), truncated=bool(truncated))
        return obs, reward, terminated, truncated, info


def make_env(env_id=ENV_IDS[0], frame_stack=1, seed=None, monitor_path=None,
             render_mode=None, record_diagnostics=False):
    if env_id not in ENV_IDS:
        raise ValueError(f"Supported DoorKey environments: {ENV_IDS}")
    if frame_stack not in (1, 2, 4):
        raise ValueError("frame_stack must be 1, 2 or 4")

    def factory():
        env = gym.make(env_id, render_mode=render_mode)
        env = EpisodeOutcome(ImgObsWrapper(env), record_diagnostics=record_diagnostics)
        if monitor_path is not None:
            Path(monitor_path).parent.mkdir(parents=True, exist_ok=True)
        return Monitor(env, filename=str(monitor_path) if monitor_path else None,
                       info_keywords=("is_success",))

    env = VecTransposeImage(DummyVecEnv([factory]))
    if frame_stack > 1:
        # Oldest -> newest along C; reset pads history with zeros, including auto-reset.
        env = VecFrameStack(env, n_stack=frame_stack, channels_order="first")
    if seed is not None:
        env.seed(seed)
        env.action_space.seed(seed)
    return env
