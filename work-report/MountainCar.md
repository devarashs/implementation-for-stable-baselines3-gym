# MountainCar-v0 with DQN

**Task.** A car in a valley is too weak to drive straight up to the flag at position 0.5, so it must rock back and forth to build speed. The agent sees position and velocity, and pushes left, right or not at all. Each step costs 1, and an episode stops after 200 steps. Nothing tells the agent that it is getting closer, so it learns only after reaching the flag by chance.

**Agent.** DQN with a network of two layers of 64 ReLU units. It falls to 5% random actions over the first 30% of training. Learning starts after 10,000 steps, and the target network is copied every 500 steps. The default is 1,000,000 steps.

**Choosing the model.** Every 10,000 steps the agent plays 5 deterministic episodes, and the best checkpoint is kept.

**Result.** With 100,000 steps, none of three seeds reached the threshold of -110, and one scored the minimum of -200 in every test episode: see [the results table](README.md#results). The default budget has not been measured.

Code: [train.py](../mountaincar-scripts/train.py), [play.py](../mountaincar-scripts/play.py)
