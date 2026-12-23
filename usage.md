# Usage Guide

This guide explains how to set up your environment and run each pipeline.

## 1. Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run this from the repository root:

```bash
uv sync --all-extras
```

This creates `.venv` with the versions pinned in `uv.lock` (and downloads Python 3.12 if you do not have it).

| Extra | Needed for |
| --- | --- |
| `box2d` | LunarLander |
| `render` | Watching an agent in a window (all `play` scripts except MiniHack) |

To install only one, use for example `uv sync --extra box2d`. PyTorch is the CPU build, which is enough for these small networks.

### MiniHack (Linux only)

MiniHack depends on NLE, which publishes Linux wheels only and requires an older Gymnasium than the other scripts use. It therefore has its own environment, `minihack-scripts/.venv`, with its own lockfile:

```bash
uv sync --project minihack-scripts
```

On Windows, use WSL.

## 2. Where to Run

Run every command below from the repository root. Logs and models are written relative to the current directory, and trained models are not included in the repository.

## 3. Train Pipelines

### 3.1 Acrobot-v1 with DQN

```bash
uv run python -m acrobot-scripts.train
```

### 3.2 CartPole-v1 with PPO

```bash
uv run python -m cartpole-scripts.train
```

### 3.3 MountainCar-v0 with DQN

```bash
uv run python -m mountaincar-scripts.train
```

### 3.4 MountainCar-Continuous-v0 with SAC

```bash
uv run python -m mountaincar-continuous-scripts.train
```

### 3.5 LunarLander-v3 with DQN

```bash
uv run python -m lunarlander-scripts.train
```

### 3.6 MiniHack-Room-5x5-v0 with PPO

```bash
uv run --project minihack-scripts python -m minihack-scripts.train
```

Every trainer accepts `--seed` (default 0) and `--timesteps`. The seed fixes the networks, the exploration and every training episode. The evaluation episodes come from `seed + 1`. MiniHack follows the same rule: NLE forgets its seed after each reset, so a wrapper draws a new one for every episode.

During training, the agent is evaluated regularly with deterministic actions. The best one so far is saved as `models/<name>/best/best_model.zip`.

## 4. Play Pipelines

Play scripts load that best model and act deterministically. Options:

| Option | Meaning |
| --- | --- |
| `--episodes 5` | How many episodes to play |
<<<<<<< HEAD
| `--seed 0` | Seed for the starting states |
| `--save-scores FILE` | Write every return, the commands, commit, seeds and package versions to a JSON file |
=======
| `--seed 0` | Seed for the sequence of episodes. The episodes start differently, and the same seed repeats the sequence. |
>>>>>>> ci/lint-and-smoke-training
| `--no-render` | Print the returns without opening a window |
| `--model-path PATH` | Another model, such as the final one (`models/dqn_acrobot.zip`). Only load files you trust: loading a model can run code. |

### 4.1 Acrobot-v1 with DQN

```bash
uv run python -m acrobot-scripts.play
```

### 4.2 CartPole-v1 with PPO

```bash
uv run python -m cartpole-scripts.play
```

### 4.3 MountainCar-v0 with DQN

```bash
uv run python -m mountaincar-scripts.play
```

### 4.4 MountainCar-Continuous-v0 with SAC

```bash
uv run python -m mountaincar-continuous-scripts.play
```

### 4.5 LunarLander-v3 with DQN

```bash
uv run python -m lunarlander-scripts.play
```

### 4.6 MiniHack-Room-5x5-v0 with PPO

```bash
uv run --project minihack-scripts python -m minihack-scripts.play
```

## 5. To Open TensorBoard After Training

```bash
uv run tensorboard --logdir acrobot-scripts/logs
```
