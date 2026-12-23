from stable_baselines3 import PPO

from common import play

from .wrappers import make_env

if __name__ == "__main__":
    play(PPO, make_env, "models/minihack/best/best_model.zip", draw_each_step=True)
