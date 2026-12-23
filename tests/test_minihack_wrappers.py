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
        self.next_seed = None
        self._max_episode_steps = 100
        self.last_observation = (np.zeros(27, dtype=np.int64),)

    def seed(self, core, disp, reseed):
        self.next_seed = core

    def _obs(self):
        return {"blstats": self.last_observation[0]}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.last_observation[0][:2] = self.start
        # NLE uses a seed for one reset only.
        self.episode_seed, self.next_seed = self.next_seed, None
        self.steps = 0
        return self._obs(), {"end_status": self.StepStatus.RUNNING}

    def step(self, action):
        stats = self.last_observation[0]
        target = stats[:2] + MOVES[action]
        if ((target >= 0) & (target <= 4)).all():
            stats[:2] = target
        self.steps += 1
        success = tuple(stats[:2]) == self.goal
        status = self.StepStatus.TASK_SUCCESSFUL if success else self.StepStatus.RUNNING
        if not success and self.steps >= self._max_episode_steps:
            # At its own limit NLE quits the game, blanks the arrays and says terminated.
            status = self.StepStatus.ABORTED
            stats[:] = 0
        return self._obs(), float(success), bool(status), False, {"end_status": status}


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


def test_the_step_limit_is_a_truncation():
    env = wrappers.limit_steps(FakeRoom(start=(2, 0)))
    env.reset()
    steps = [env.step(0) for _ in range(100)]
    assert [step[2:4] for step in steps] == [(False, False)] * 99 + [(False, True)]
    assert wrappers.position(steps[-1][0]) == (2, 0)


def test_every_episode_gets_its_own_reproducible_seed():
    def episode_seeds(seed):
        env = wrappers.SeedWrapper(FakeRoom(start=(0, 0)))
        seeds = []
        for episode in range(5):
            env.reset(seed=seed if episode == 0 else None)
            seeds.append(env.unwrapped.episode_seed)
        return seeds

    first = episode_seeds(1)
    assert None not in first and len(set(first)) == 5
    assert episode_seeds(1) == first
    assert episode_seeds(2) != first
