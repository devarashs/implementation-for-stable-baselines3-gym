# Reports

One short page per environment: what the task is, how the agent is trained, and what has been measured.

## Results

Each row is one training run. The best model saved during that run then played 100 new episodes (evaluation seed 1000) with deterministic actions. "Threshold" is the mean return at which Gymnasium considers the environment solved.

| Environment | Training steps | Training seed | Mean return | Threshold | Reached | Raw scores |
| --- | --- | --- | --- | --- | --- | --- |
| CartPole-v1 | 10,000 | 0 | 422.1 | 475 | no | [cartpole-seed0.json](../results/cartpole-seed0.json) |
| CartPole-v1 | 10,000 | 1 | 388.3 | 475 | no | [cartpole-seed1.json](../results/cartpole-seed1.json) |
| CartPole-v1 | 10,000 | 2 | 443.8 | 475 | no | [cartpole-seed2.json](../results/cartpole-seed2.json) |
| CartPole-v1 | 10,000 | 3 | 500.0 | 475 | yes | [cartpole-seed3.json](../results/cartpole-seed3.json) |
| CartPole-v1 | 10,000 | 4 | 391.0 | 475 | no | [cartpole-seed4.json](../results/cartpole-seed4.json) |
| Acrobot-v1 | 100,000 | 0 | -88.0 | -100 | yes | [acrobot-seed0.json](../results/acrobot-seed0.json) |
| Acrobot-v1 | 100,000 | 1 | -88.7 | -100 | yes | [acrobot-seed1.json](../results/acrobot-seed1.json) |
| Acrobot-v1 | 100,000 | 2 | -134.4 | -100 | no | [acrobot-seed2.json](../results/acrobot-seed2.json) |
| MountainCar-v0 | 100,000 | 0 | -194.2 | -110 | no | [mountaincar-seed0.json](../results/mountaincar-seed0.json) |
| MountainCar-v0 | 100,000 | 1 | -200.0 | -110 | no | [mountaincar-seed1.json](../results/mountaincar-seed1.json) |
| MountainCar-v0 | 100,000 | 2 | -143.6 | -110 | no | [mountaincar-seed2.json](../results/mountaincar-seed2.json) |

What this shows, and what it does not:

- The training seed alone moves the result a lot, so a single good run proves little. Three to five seeds are still few.
- CartPole used its default budget. Acrobot and MountainCar used 100,000 steps, a tenth of their default, to keep the runs short. Their default budgets have not been measured.
- LunarLander, continuous MountainCar and MiniHack have only been trained for about 10,000 steps, in the automated tests. That proves that the scripts run, not that the agents learn, so there are no results for them.

The JSON files hold every episode's return, the seeds and the package versions. To repeat a run:

```bash
uv run python -m acrobot-scripts.train --seed 0 --timesteps 100000
uv run python -m acrobot-scripts.play --no-render --episodes 100 --seed 1000 --save-scores results/acrobot-seed0.json
```

The same seed gives the same result on the same machine and versions. Another platform or PyTorch version can give a different one.

## Pages

| Environment | Algorithm |
| --- | --- |
| [CartPole-v1](CartPole.md) | PPO |
| [Acrobot-v1](Acrobot.md) | DQN |
| [MountainCar-v0](MountainCar.md) | DQN |
| [MountainCarContinuous-v0](MountainCarContinuous.md) | SAC |
| [LunarLander-v3](LunarLander.md) | DQN |
| [MiniHack-Room-5x5-v0](MiniHack.md) | PPO |

Earlier versions of these reports said that all six environments were solved with fixed seeds. No scores had been kept and no script set a seed, so those claims were removed.

For tuned hyperparameters and larger benchmarks, see [rl-baselines3-zoo](https://github.com/DLR-RM/rl-baselines3-zoo).
