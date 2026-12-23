import gymnasium as gym
from stable_baselines3 import PPO

from common import play


def make_env(render_mode, seed):
    return gym.make("CartPole-v1", render_mode=render_mode)


if __name__ == "__main__":
    play(PPO, make_env, "models/cartpole/best/best_model.zip")
