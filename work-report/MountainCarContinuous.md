# MountainCarContinuous-v0 with SAC

**Task.** The same valley as [MountainCar](MountainCar.md), but the push is any value from -1 to 1 and the flag is at 0.45. Each step costs 0.1 times the push squared, and reaching the flag pays 100. An episode stops after 999 steps. Doing nothing scores 0, which is better than trying and failing, so agents easily learn to stand still.

**Agent.** SAC with two layers of 256 units in each network, for 500,000 steps by default. SAC also rewards randomness in its own actions, which helps it explore.

**Shaped training reward.** During training only, each step also pays `0.1 * (position + 1.2) + 15 * |velocity|`, to encourage building speed. This has a side effect. For two hand-written policies ([test](../tests/test_mountaincar_reward.py)):

| Policy | Native return | Shaped return |
| --- | --- | --- |
| Swings up and finishes | 89.4 | 144.3 |
| Rocks in the valley until time runs out | -99.9 | 573.6 |

The shaped reward pays more for never finishing. Evaluation therefore uses the native reward, every 5,000 steps with 5 deterministic episodes. The training reward still has this flaw; potential-based shaping would avoid it.

**Result.** No 100-episode result yet. In the short runs for [lesson 1](../lessons/1-shaped-reward.md), all three seeds reached the flag in all 5 evaluation episodes after 15,000 steps, with native returns of about 94 to 95. The threshold is 90. The default budget has not been measured.

Code: [train.py](../mountaincar-continuous-scripts/train.py), [play.py](../mountaincar-continuous-scripts/play.py)
