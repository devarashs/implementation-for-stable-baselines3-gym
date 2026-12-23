"""Lesson 1: score the same checkpoints with the shaped and the native reward.

Runs the real continuous MountainCar trainer, and records what each evaluation
episode would have scored with the shaped reward as well.
"""

import importlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from common import run_details, train_options

train = importlib.import_module("mountaincar-continuous-scripts.train")
native_env = train.make_eval_env


class BothRewards(gym.Wrapper):
    """Return the native reward, and keep each episode's total for both rewards."""

    def __init__(self, env):
        super().__init__(env)
        self.shaping = train.ShapedRewardWrapper(env)
        self.episodes = []

    def reset(self, **kwargs):
        self.native = self.shaped = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.native += float(reward)
        self.shaped += float(self.shaping.reward(reward))
        if terminated or truncated:
            self.episodes.append((self.native, self.shaped, terminated))
        return obs, reward, terminated, truncated, info


def main():
    options = train_options(timesteps=30_000)  # the trainer reads the same options
    env = BothRewards(native_env())
    train.make_eval_env = lambda: env
    train.main()

    # The trainer evaluates 5 episodes after every 5,000 steps.
    checkpoints = []
    for number, episodes in enumerate(np.array(env.episodes).reshape(-1, 5, 3), start=1):
        native, shaped, reached = episodes.T
        checkpoints.append(
            {
                "steps": number * 5_000,
                "native_returns": native.tolist(),
                "shaped_returns": shaped.tolist(),
                "reached_flag": int(reached.sum()),
            }
        )
    arguments = f"--seed {options.seed} --timesteps {options.timesteps}"
    record = {
        "command": f"python -m lessons.shaped_reward {arguments}",
        **run_details(),
        "training_seed": options.seed,
        "checkpoints": checkpoints,
    }
    path = Path(f"lessons/data/shaped_reward-seed{options.seed}.json")
    path.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
