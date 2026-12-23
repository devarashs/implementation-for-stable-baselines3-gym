# 1. The score that prefers failure

In continuous MountainCar, a weak car must rock back and forth to reach a flag. Reaching it pays 100, and pushing costs a little. The flag is hard to find by chance, so the trainer added a bonus for speed and for being further right. That is called reward shaping.

## The broken code

```python
env = Monitor(ShapedRewardWrapper(gym.make("MountainCarContinuous-v0")))
eval_env = Monitor(ShapedRewardWrapper(gym.make("MountainCarContinuous-v0")))  # the bug
```

The evaluation environment decides which model is saved as the best one. Here it uses the bonus too.

## The symptom

Good-looking scores from an agent that never finishes. Two hand-written policies show how far this can go:

| Policy | Reaches the flag | Native return | Shaped return |
| --- | --- | --- | --- |
| Swing up and finish | yes | 89.4 | 144.3 |
| Rock in the valley until time runs out | no | -99.9 | 573.6 |

The bonus is paid on every step, so a long failure earns more than a short success.

We also trained SAC with three seeds and scored each checkpoint both ways (mean of 5 episodes):

| Seed | Steps | Reached the flag | Native return | Shaped return |
| --- | --- | --- | --- | --- |
| 0 | 5,000 | 0 of 5 | -0.3 | 118.6 |
| 0 | 10,000 | 0 of 5 | -0.3 | 108.5 |
| 0 | 15,000 | 5 of 5 | 94.2 | 125.0 |
| 1 | 5,000 | 0 of 5 | -1.0 | 111.2 |
| 1 | 10,000 | 0 of 5 | -1.0 | 109.7 |
| 1 | 15,000 | 5 of 5 | 94.2 | 128.2 |
| 2 | 5,000 | 0 of 5 | -1.1 | 103.7 |
| 2 | 10,000 | 0 of 5 | -1.1 | 99.9 |
| 2 | 15,000 | 5 of 5 | 95.0 | 129.1 |

At 5,000 steps the agent has learned nothing, yet its shaped score is already above 100, the most the real task can pay. In these runs the best checkpoint still won, but only just: with seed 0 it scored 125.0, against 118.6 for one that never moved far enough to finish. The native return leaves no doubt.

## How to notice it

- Compare the score with what the task can pay. A return above the maximum is not the task's return.
- Count successes as well as reward.
- Score a policy that you know is bad. It should lose.

## The fix

Shape the training reward if you need to, but judge on the real one:

```python
eval_env = Monitor(gym.make("MountainCarContinuous-v0"))
```

Data: [seed 0](data/shaped_reward-seed0.json), [seed 1](data/shaped_reward-seed1.json), [seed 2](data/shaped_reward-seed2.json). To repeat a run: `uv run python -m lessons.shaped_reward --seed 0`
