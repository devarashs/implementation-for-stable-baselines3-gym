# CartPole-v1 with PPO

**Task.** Push a cart left or right so that the pole on it stays upright. The agent sees four numbers: cart position and velocity, pole angle and angular velocity. It earns +1 per step. An episode ends when the pole leans more than 12 degrees, the cart moves more than 2.4 units from the centre, or 500 steps have passed.

**Agent.** PPO with the Stable-Baselines3 defaults for 10,000 steps. The policy and the value function are two separate networks, each with two layers of 64 tanh units. PPO clips each update so that the new policy cannot move far from the one that collected the data.

**Choosing the model.** Every 2,000 steps the agent plays 5 deterministic episodes, and the best checkpoint is kept.

**Result.** One of five seeds reached the threshold of 475: see [the results table](README.md#results). 10,000 steps is a small budget, and 5 evaluation episodes are a noisy way to choose a checkpoint.

Code: [train.py](../cartpole-scripts/train.py), [play.py](../cartpole-scripts/play.py)
