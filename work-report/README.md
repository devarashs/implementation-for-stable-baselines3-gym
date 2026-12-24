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
- Continuous MountainCar has only a short check with 5 evaluation episodes per seed; see [its page](MountainCarContinuous.md).
- LunarLander and MiniHack have only been trained for about 10,000 steps, in the automated tests. That proves that the scripts run, not that the agents learn, so there are no results for them.

These commands produced all of the rows. Each run overwrites the previous model, so every agent plays right after its training.

```bash
for seed in 0 1 2 3 4; do
  uv run python -m cartpole-scripts.train --seed $seed --timesteps 10000
  uv run python -m cartpole-scripts.play --no-render --episodes 100 --seed 1000 --save-scores results/cartpole-seed$seed.json
done
for name in acrobot mountaincar; do
  for seed in 0 1 2; do
    uv run python -m $name-scripts.train --seed $seed --timesteps 100000
    uv run python -m $name-scripts.play --no-render --episodes 100 --seed 1000 --save-scores results/$name-seed$seed.json
  done
done
```

Each JSON file holds its own two commands, the commit, the seeds, the package versions and every episode's return. The commands and commit were added to these files afterwards: the runs were made just before commit `5d9fd6a`, with the same training scripts that it contains. New files record them automatically.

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
