import gymnasium as gym
from stable_baselines3 import DQN

from common import play


def make_env(render_mode, seed):
    return gym.make("Acrobot-v1", render_mode=render_mode)


if __name__ == "__main__":
    play(DQN, make_env, "models/acrobot/best/best_model.zip")
