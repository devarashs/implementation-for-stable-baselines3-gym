# 2. The penalty that compared a thing with itself

In MiniHack, an agent walks through a room to the stairs. The trainer wanted to discourage walking into walls: if the position has not changed after a move, subtract 0.1.

## The broken code

```python
prev_pos = self.unwrapped.last_observation
obs, reward, terminated, truncated, info = self.env.step(action)
curr_pos = self.unwrapped.last_observation

if prev_pos == curr_pos and action < 4:
    reward -= 0.1
```

There are two mistakes:

- `last_observation` is not a position, and the game reuses the same arrays on every step. Both names point to the same object, so they are always equal.
- Actions 0 to 3 are only the moves N, E, S and W. The four diagonal moves are left out.

## The symptom

None that you would see in a success rate. We measured this in a small walled room that reuses its array in the same way, so that it runs on any computer. It is a stand-in, not MiniHack itself.

| Move | Broken: free | Broken: into a wall | Fixed: free | Fixed: into a wall |
| --- | --- | --- | --- | --- |
| N, E, S, W | -0.1 | -0.1 | 0 | -0.1 |
| NE, SE, SW, NW | 0 | 0 | 0 | -0.1 |

The broken penalty has nothing to do with walls. It is a tax on straight moves. We then trained PPO for 20,000 steps to reach a goal four steps to the east:

| Penalty | Seed | Reached the goal | Path |
| --- | --- | --- | --- |
| Broken | 0 | yes | SE, NE, SE, NE |
| Broken | 1 | yes | SE, NE, SE, NE |
| Broken | 2 | yes | SE, NE, SE, NE |
| Fixed | 0 | yes | SE, NE, E, E |
| Fixed | 1 | yes | SE, E, NE, E |
| Fixed | 2 | yes | SE, E, NE, E |

Every agent succeeds in four moves with a perfect return of 1. But with the broken penalty all three agents zigzag and never take a straight step east, because straight steps cost them reward.

## How to notice it

- Test the reward by hand: one free move and one blocked move, for every action.
- Watch the agent. A strange habit often points to a strange reward.
- Be suspicious when "before" and "after" come from the same variable. Many simulators reuse their arrays.

## The fix

Copy the numbers that you need before the next step, and compare those:

```python
x, y = obs["blstats"][:2]
new_position = int(x), int(y)
if new_position == self.last_position and not terminated:
    reward -= 0.1
```

Data: [wall_penalty.json](data/wall_penalty.json). To repeat it: `uv run python -m lessons.wall_penalty`
