import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from common import train_options

from .wrappers import make_env


def main():
    args = train_options(timesteps=1_000_000)

    # Setup directories
    log_dir = "minihack-scripts/logs"
    models_dir = "models/minihack"
    checkpoint_dir = f"{models_dir}/checkpoints"
    best_model_dir = f"{models_dir}/best"
    eval_log_dir = f"{log_dir}/eval"

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(eval_log_dir, exist_ok=True)

    # Environments
    env = Monitor(make_env(wall_penalty=True))
    # Judge the environment's own reward, not the shaped one
    eval_env = Monitor(make_env())
    eval_env.reset(seed=args.seed + 1)

    # Model and policy
    policy_kwargs = dict(net_arch=[128, 128])
    model = PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        seed=args.seed,
        tensorboard_log=log_dir,
        policy_kwargs=policy_kwargs,
        n_steps=4096,
        batch_size=128,
        gae_lambda=0.95,
        gamma=0.99,
        n_epochs=5,
        learning_rate=5e-5,
        clip_range=0.1,
        ent_coef=0.01,
    )

    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=eval_log_dir,
        eval_freq=10_000,
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path=checkpoint_dir,
        name_prefix="ppo_minihack"
    )

    # Training
    model.learn(
        total_timesteps=args.timesteps,
        callback=[eval_callback, checkpoint_callback]
    )

    # Save final model
    model.save(f"{models_dir}/ppo_minihack_room")


if __name__ == "__main__":
    main()
