# LunarLander-v3 with DQN

**Task.** Land a craft between two flags. The agent sees eight numbers: position, velocity, angle, angular velocity, and whether each leg touches the ground. It can do nothing, fire the left or right engine, or fire the main engine. It is paid for approaching the pad slowly and upright, pays for fuel, and gets +100 for landing safely or -100 for crashing. An episode stops after 1,000 steps.

**Agent.** DQN with a network of two layers of 64 ReLU units and a learning rate of 0.0001. It falls to 5% random actions over the first 30% of training. Learning starts after 10,000 steps. The default is 1,000,000 steps.

**Choosing the model.** Every 10,000 steps the agent plays 5 deterministic episodes, and the best checkpoint is kept.

**Result.** None recorded yet. The threshold is 200.

Code: [train.py](../lunarlander-scripts/train.py), [play.py](../lunarlander-scripts/play.py)
