# 3. The lucky seed

Training starts from random networks and explores at random. The seed fixes those random choices. The reports in this repository once said "solved", but no script set a seed and nobody had kept the scores.

## The broken code

```python
model = PPO("MlpPolicy", env)
model.learn(total_timesteps=10_000)
# It scored 500 out of 500. Solved!
```

Nothing is wrong with these lines. The mistake is what we conclude from running them once.

## The symptom

A perfect score that others cannot repeat. This is the same CartPole trainer with ten seeds. Each trained agent then played the same 100 episodes:

| Seed | Mean return |
| --- | --- |
| 0 | 422.1 |
| 1 | 388.3 |
| 2 | 443.8 |
| 3 | 500.0 |
| 4 | 391.0 |
| 5 | 453.1 |
| 6 | 500.0 |
| 7 | 314.0 |
| 8 | 331.5 |
| 9 | 326.6 |

CartPole counts as solved at 475. Two of the ten runs reached it, both with a perfect 500. Someone who ran only seed 3 would report a solved task. Someone who ran only seed 7 would report a poor agent. The code is the same. Over all ten, the mean is 407.0 and the standard deviation is 68.7.

Small groups mislead too: seeds 0 to 4 average 429.0 and seeds 5 to 9 average 385.0. If those had been two versions of the code, the first would have looked better, but they are the same version.

## How to notice it

- Ask how many seeds are behind a number. If nobody says, assume one.
- Run your best result again with another seed.
- Before you believe that a change helped, check that the difference is larger than the spread between seeds.

## The fix

Set the seed, run several, and report all of them:

```bash
for seed in 0 1 2 3 4 5 6 7 8 9; do
  uv run python -m cartpole-scripts.train --seed $seed --timesteps 10000
  uv run python -m cartpole-scripts.play --no-render --episodes 100 --seed 1000 --save-scores lessons/data/cartpole-seed$seed.json
done
```

Do not pick the best seed. A seed makes a run repeatable; it does not make it typical.

Data: seeds 0 to 4 are in [results/](../results), seeds 5 to 9 in [data/](data).
