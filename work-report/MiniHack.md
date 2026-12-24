# MiniHack-Room-5x5-v0 with PPO

**Task.** Walk through an empty 5x5 NetHack room to the stairs. The eight actions are the compass moves, in the order N, E, S, W, NE, SE, SW, NW. Reaching the stairs pays 1 and ends the episode. An action that takes no game time, such as walking into a wall, costs 0.01. An episode stops after 100 steps.

The agent always starts in the top left corner and the stairs are always in the bottom right, so four moves south-east solve it. An agent can memorise that path, so success here does not show navigation. `MiniHack-Room-Random-5x5-v0` would test that.

**Agent.** PPO for 1,000,000 steps by default. The observations are a dictionary (map symbols, colours, a crop around the agent, status numbers and messages), which Stable-Baselines3 flattens and joins into two layers of 128 units.

**Wall penalty.** During training only, a move that leaves the agent in place costs a further 0.1. The first version of this penalty compared an array with itself. It charged every N, E, S and W move and never a diagonal one. [Tests](../tests/test_minihack.py) now cover all eight directions.

**Choosing the model.** Every 10,000 steps the agent plays 5 deterministic episodes without the wall penalty, and the best checkpoint is kept.

**Result.** None recorded yet.

This environment runs on Linux only; see [usage.md](../usage.md#minihack-linux-only).

Code: [train.py](../minihack-scripts/train.py), [play.py](../minihack-scripts/play.py), [wrappers.py](../minihack-scripts/wrappers.py)
