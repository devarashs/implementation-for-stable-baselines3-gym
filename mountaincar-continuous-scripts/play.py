import gymnasium as gym
from stable_baselines3 import SAC

from common import play


def make_env(render_mode, seed):
    return gym.make("MountainCarContinuous-v0", render_mode=render_mode)


if __name__ == "__main__":
    play(SAC, make_env, "models/mountaincar-continuous/best/best_model.zip")
