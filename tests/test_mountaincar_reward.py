"""The evaluation reward must prefer finishing to rocking in the valley."""

import importlib

import numpy as np

train = importlib.import_module("mountaincar-continuous-scripts.train")


def finish(position, velocity):
    return 1.0 if velocity >= 0 else -1.0


def loiter(position, velocity):
    # Swing as fast as possible, but brake before the flag at 0.45.
    if position > -0.3 and velocity > 0:
        return -1.0
    return finish(position, velocity)


def episode_return(env, policy):
    obs, _ = env.reset(seed=0)
    total, done = 0.0, False
    while not done:
        action = np.array([policy(*obs)], dtype=np.float32)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        done = terminated or truncated
    return total, terminated


def test_evaluation_ranks_finishing_first():
    finished, reached_flag = episode_return(train.make_eval_env(), finish)
    loitered, loiterer_reached_flag = episode_return(train.make_eval_env(), loiter)
    assert reached_flag and not loiterer_reached_flag
    assert finished > 0 > loitered


def test_training_reward_ranks_loitering_first():
    # Why the shaped reward must not pick the best model.
    finished, _ = episode_return(train.make_train_env(), finish)
    loitered, _ = episode_return(train.make_train_env(), loiter)
    assert loitered > finished
