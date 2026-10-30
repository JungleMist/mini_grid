"""One observation pipeline shared by training, validation and transfer evaluation."""

from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401 -- register environments
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage

ENV_IDS = ("MiniGrid-DoorKey-6x6-v0", "MiniGrid-DoorKey-8x8-v0")


class EpisodeOutcome(gym.Wrapper):
    """Record native termination without modifying observations or rewards."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            # DoorKey only rewards reaching the goal (also valid on the last step).
            info = dict(info, is_success=bool(terminated and reward > 0),
                        terminated=bool(terminated), truncated=bool(truncated))
        return obs, reward, terminated, truncated, info


def make_env(env_id=ENV_IDS[0], frame_stack=1, seed=None, monitor_path=None,
             render_mode=None):
    if env_id not in ENV_IDS:
        raise ValueError(f"Supported DoorKey environments: {ENV_IDS}")
    if frame_stack not in (1, 2, 4):
        raise ValueError("frame_stack must be 1, 2 or 4")

    def factory():
        env = gym.make(env_id, render_mode=render_mode)
        env = EpisodeOutcome(ImgObsWrapper(env))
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
