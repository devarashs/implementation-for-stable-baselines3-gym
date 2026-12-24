"""The MiniHack scripts against the real game (Linux, minihack-scripts environment)."""

import importlib

import numpy as np
import pytest

pytest.importorskip("minihack")
wrappers = importlib.import_module("minihack-scripts.wrappers")

NORTH, EAST, SOUTH, WEST, NORTH_EAST, SOUTH_EAST, SOUTH_WEST, NORTH_WEST = range(8)


def rewards(env, actions):
    env.reset()
    return [env.step(action)[1] for action in actions]


def test_only_blocked_moves_cost_the_wall_penalty():
    # The agent starts in the top left corner; MiniHack itself charges nothing
    # for a move and 0.01 for an action that takes no game time.
    env = wrappers.make_env(wall_penalty=True)
    assert all(r <= -0.1 for r in rewards(env, [NORTH, WEST, NORTH_WEST, NORTH_EAST, SOUTH_WEST]))
    assert all(r > -0.1 for r in rewards(env, [EAST, SOUTH, WEST, NORTH, SOUTH_EAST]))


def test_the_diagonal_reaches_the_stairs():
    env = wrappers.make_env(wall_penalty=True)
    env.reset()
    steps = [env.step(SOUTH_EAST) for _ in range(4)]
    assert [info["is_success"] for *_, info in steps] == [False, False, False, True]
    _, reward, terminated, _, _ = steps[-1]
    assert terminated and reward == pytest.approx(1)


def test_the_step_limit_is_a_truncation_with_a_usable_observation():
    env = wrappers.make_env()
    env.reset()
    start = env.step(NORTH)[0]["chars"].copy()
    for _ in range(98):
        *_, terminated, truncated, info = env.step(NORTH)
        assert not (terminated or truncated)
    obs, _, terminated, truncated, info = env.step(NORTH)
    assert (terminated, truncated, info["is_success"]) == (False, True, False)
    # PPO estimates the value of this observation, so it must still show the room.
    assert np.array_equal(obs["chars"], start)


def test_the_seed_covers_every_episode_of_a_random_room():
    # The usual room is always the same, which would hide a lost seed.
    def rooms(seed):
        env = wrappers.make_env(env_id="MiniHack-Room-Random-5x5-v0")
        maps = []
        for episode in range(6):
            obs, _ = env.reset(seed=seed if episode == 0 else None)
            maps.append(obs["chars"].tobytes())
        return maps

    first = rooms(1)
    assert len(set(first)) > 1
    assert rooms(1) == first
    assert rooms(2) != first


def test_play_loads_what_train_saves(run):
    trained = run("minihack-scripts.train", "--timesteps", 10_200)
    assert trained.returncode == 0, trained.stderr

    command = ("minihack-scripts.play", "--no-render", "--episodes", 2)
    played = run(*command)
    assert played.returncode == 0, played.stderr
    assert "success: " in played.stdout
    assert run(*command).stdout == played.stdout
