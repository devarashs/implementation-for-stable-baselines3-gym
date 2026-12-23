"""Lesson 2: train the same agent with the broken and the fixed wall penalty.

A small walled room stands in for MiniHack, so this runs on every platform.
Like NLE, it reuses its observation array on every step.
"""

import importlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from common import run_details

FixedPenalty = importlib.import_module("minihack-scripts.wrappers").WallPenaltyWrapper

STEPS = 20_000
SEEDS = [0, 1, 2]
NAMES = ["N", "E", "S", "W", "NE", "SE", "SW", "NW"]
MOVES = [(0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1)]


class BrokenPenalty(gym.Wrapper):
    """The wrapper as it was in this repository."""

    def step(self, action):
        prev_pos = self.unwrapped.last_observation
        obs, reward, terminated, truncated, info = self.env.step(action)
        curr_pos = self.unwrapped.last_observation

        if prev_pos == curr_pos and action < 4:
            reward -= 0.1
        return obs, reward, terminated, truncated, info


class Room(gym.Env):
    """Walk along the top wall of a 5x5 room. Reaching the far corner pays 1."""

    action_space = gym.spaces.Discrete(8)
    observation_space = gym.spaces.Dict({"blstats": gym.spaces.Box(0, 4, (2,), np.int64)})
    goal = (4, 0)

    def __init__(self, start=(0, 0)):
        self.start = start
        self.last_observation = (np.zeros(2, dtype=np.int64),)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.last_observation[0][:] = self.start
        return {"blstats": self.last_observation[0]}, {}

    def step(self, action):
        position = self.last_observation[0]
        target = position + MOVES[action]
        if ((target >= 0) & (target <= 4)).all():
            position[:] = target
        done = tuple(position) == self.goal
        return {"blstats": position}, float(done), done, False, {}


def charge(penalty, start, action):
    env = penalty(Room(start))
    env.reset()
    return round(env.step(action)[1], 2)


def train_and_play(penalty, seed):
    env = gym.wrappers.TimeLimit(penalty(Room()), 50)
    model = PPO("MultiInputPolicy", env, seed=seed)
    model.learn(STEPS)

    path, total, done = [], 0.0, False
    obs, _ = env.reset()
    while not done:
        action = int(model.predict(obs, deterministic=True)[0])
        obs, reward, terminated, truncated, _ = env.step(action)
        path.append(NAMES[action])
        total += reward
        done = terminated or truncated
    return {"seed": seed, "reached_goal": terminated, "path": path, "training_return": total}


def main():
    details = {"command": "python -m lessons.wall_penalty", **run_details()}
    record = {**details, "training_steps": STEPS}
    for name, penalty in {"broken": BrokenPenalty, "fixed": FixedPenalty}.items():
        moves = {}
        for action, (dx, dy) in enumerate(MOVES):
            wall = (2 + 2 * dx, 2 + 2 * dy)
            # The NE corner is the goal, so use the tile below it there.
            wall = (4, 1) if wall == Room.goal else wall
            moves[NAMES[action]] = {
                "free": charge(penalty, (2, 2), action),
                "blocked": charge(penalty, wall, action),
            }
        runs = [train_and_play(penalty, seed) for seed in SEEDS]
        record[name] = {"charge_per_move": moves, "runs": runs}
    Path("lessons/data/wall_penalty.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
