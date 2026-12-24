"""Lesson 1: score the same checkpoints with the shaped and the native reward.

Compares two hand-written policies, then runs the real continuous MountainCar
trainer and records what each evaluation episode scores with both rewards.
"""

import importlib
import json
import os
import sys
import tempfile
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


def finish(position, velocity):
    return 1.0 if velocity >= 0 else -1.0


def loiter(position, velocity):
    # Swing as fast as possible, but brake long before the flag at 0.45.
    if position > -0.3 and velocity > 0:
        return -1.0
    return finish(position, velocity)


def play_policy(policy):
    env = BothRewards(native_env())
    obs, _ = env.reset(seed=0)
    while not env.episodes:
        obs, *_ = env.step(np.array([policy(*obs)], dtype=np.float32))
    native, shaped, reached = env.episodes[0]
    return {"native_return": native, "shaped_return": shaped, "reached_flag": reached}


def main():
    options = train_options(timesteps=15_000)
    arguments = f"--seed {options.seed} --timesteps {options.timesteps}"
    path = Path(f"lessons/data/shaped_reward-seed{options.seed}.json").resolve()

    env = BothRewards(native_env())
    train.make_eval_env = lambda: env
    sys.argv[1:] = arguments.split()  # the trainer has another default for the steps
    start = Path.cwd()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        os.chdir(folder)  # keep its models and logs out of the repository
        train.main()
        os.chdir(start)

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
    record = {
        "command": f"python -m lessons.shaped_reward {arguments}",
        **run_details(),
        "policies": {"finish": play_policy(finish), "loiter": play_policy(loiter)},
        "training_seed": options.seed,
        "checkpoints": checkpoints,
    }
    path.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
