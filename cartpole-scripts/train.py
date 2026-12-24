import os

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from common import train_options


def main():
    args = train_options(timesteps=10_000)

    # Directories
    log_dir = "cartpole-scripts/logs"
    models_dir = "models"
    best_model_dir = f"{models_dir}/cartpole/best"
    eval_log_dir = f"{log_dir}/eval"

    # Create necessary directories
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(eval_log_dir, exist_ok=True)

    # Create training and eval environments
    env = Monitor(gym.make("CartPole-v1"), log_dir)
    eval_env = Monitor(gym.make("CartPole-v1"), eval_log_dir)
    eval_env.reset(seed=args.seed + 1)

    # Evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=eval_log_dir,
        eval_freq=2_000,
        deterministic=True,
        render=False,
    )

    # Create PPO agent
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=log_dir, seed=args.seed)

    # Train agent with evaluation
    model.learn(total_timesteps=args.timesteps, callback=eval_callback)

    # Save final model
    model.save("models/ppo_cartpole")


if __name__ == "__main__":
    main()
