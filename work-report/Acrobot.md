# Acrobot-v1 with DQN

**Task.** Two links hang from a fixed point, and only the joint between them has a motor. Swing the free end more than one link length above the fixed point. The agent sees the sine and cosine of both joint angles and both angular velocities, and applies a torque of -1, 0 or +1. Each step costs 1 until the goal is reached, and an episode stops after 500 steps.

**Agent.** DQN with a network of two layers of 64 ReLU units. It explores at random at first, falling to 5% random actions over the first 30% of training. Learning starts after 5,000 steps, and the target network is copied every 500 steps. The loss is Huber loss, not squared error. The default is 1,000,000 steps.

**Choosing the model.** Every 10,000 steps the agent plays 5 deterministic episodes, and the best checkpoint is kept.

**Result.** With 100,000 steps, two of three seeds reached the threshold of -100: see [the results table](README.md#results). The default budget has not been measured.

Code: [train.py](../acrobot-scripts/train.py), [play.py](../acrobot-scripts/play.py)
