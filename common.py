"""Command-line options and the play loop shared by the example scripts."""

import argparse
import time
from pathlib import Path


def train_options(timesteps):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=timesteps)
    return parser.parse_args()


def play(algorithm, make_env, model_path, draw_each_step=False):
    """Run a saved agent with deterministic actions and print each return.

    Gymnasium's own environments draw themselves in "human" mode. Set
    draw_each_step for environments that need an explicit render() call.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=Path(model_path))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if not args.model_path.exists():
        parser.error(f"no model at {args.model_path}: run the matching train script first")

    model = algorithm.load(args.model_path)
    env = make_env(render_mode=None if args.no_render else "human")

    returns = []
    for episode in range(args.episodes):
        # Seed the first reset only: later episodes continue the same random stream,
        # so they start differently but the same way every time.
        obs, info = env.reset(seed=args.seed if episode == 0 else None)
        total, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            done = terminated or truncated
            if draw_each_step and not args.no_render:
                env.render()
                time.sleep(0.1)
        returns.append(total)
        outcome = f", success: {info['is_success']}" if "is_success" in info else ""
        print(f"Episode {episode + 1}: return {total:.2f}{outcome}")
    env.close()
    print(f"Mean return over {len(returns)} episodes: {sum(returns) / len(returns):.2f}")
