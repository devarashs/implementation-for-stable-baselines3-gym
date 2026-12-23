"""Wrapper logic on a small stand-in for NLE, so it runs on every platform."""

import enum
import importlib

import gymnasium as gym
import numpy as np
import pytest

wrappers = importlib.import_module("minihack-scripts.wrappers")

# NLE's order: N, E, S, W, NE, SE, SW, NW
MOVES = [(0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1)]


class FakeRoom(gym.Env):
    """A walled 5x5 room that reuses its observation array, as NLE does."""

    class StepStatus(enum.IntEnum):
        ABORTED = -1
        RUNNING = 0
        DEATH = 1
        TASK_SUCCESSFUL = 2

    action_space = gym.spaces.Discrete(8)
    observation_space = gym.spaces.Dict({"blstats": gym.spaces.Box(-99, 99, (27,), np.int64)})

    def __init__(self, start, goal=(4, 4)):
        self.start, self.goal = start, goal
        self.last_observation = (np.zeros(27, dtype=np.int64),)

    def _obs(self):
        return {"blstats": self.last_observation[0]}

    def reset(self, *, seed=None, options=None):
        self.last_observation[0][:2] = self.start
        return self._obs(), {"end_status": self.StepStatus.RUNNING}

    def step(self, action):
        stats = self.last_observation[0]
        target = stats[:2] + MOVES[action]
        if ((target >= 0) & (target <= 4)).all():
            stats[:2] = target
        done = tuple(stats[:2]) == self.goal
        status = self.StepStatus.TASK_SUCCESSFUL if done else self.StepStatus.RUNNING
        return self._obs(), float(done), done, False, {"end_status": status}


@pytest.mark.parametrize("action", range(8))
def test_a_free_move_is_not_penalised(action):
    env = wrappers.WallPenaltyWrapper(FakeRoom(start=(2, 2)))
    env.reset()
    assert env.step(action)[1] == 0


@pytest.mark.parametrize("action", range(8))
def test_a_blocked_move_is_penalised(action):
    dx, dy = MOVES[action]
    env = wrappers.WallPenaltyWrapper(FakeRoom(start=(2 + 2 * dx, 2 + 2 * dy), goal=None))
    env.reset()
    assert env.step(action)[1] == pytest.approx(-0.1)


def test_success_is_reported_only_at_the_stairs():
    env = wrappers.SuccessWrapper(FakeRoom(start=(2, 4)))
    env.reset()
    _, reward, terminated, _, info = env.step(1)
    assert (reward, terminated, info["is_success"]) == (0, False, False)
    _, reward, terminated, _, info = env.step(1)
    assert (reward, terminated, info["is_success"]) == (1, True, True)
