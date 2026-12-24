import gymnasium as gym
import numpy as np


def position(obs):
    # The first two bottom-line statistics are the agent's x and y. Copy them:
    # NLE reuses the same arrays on every step.
    x, y = obs["blstats"][:2]
    return int(x), int(y)


class WallPenaltyWrapper(gym.Wrapper):
    """Subtract 0.1 when a move leaves the agent where it was.

    Every action in the Room tasks is one of the eight compass moves.
    """

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_position = position(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        new_position = position(obs)
        # The arrays no longer describe the map once the game has ended.
        if new_position == self.last_position and not terminated:
            reward -= 0.1
        self.last_position = new_position
        return obs, reward, terminated, truncated, info


class SeedWrapper(gym.Wrapper):
    """Give NLE a new seed before every episode.

    NLE ignores reset(seed=...), and it forgets seeds set with seed() after one
    reset. Without this, every later episode uses the system's randomness.
    """

    def reset(self, *, seed=None, options=None):
        # As in Gymnasium: a seed restarts the stream, no seed continues it.
        if seed is not None or not hasattr(self, "generator"):
            self.generator = np.random.default_rng(seed)
        core, disp = (int(n) for n in self.generator.integers(2**31, size=2))
        self.unwrapped.seed(core=core, disp=disp, reseed=False)
        return self.env.reset(seed=seed, options=options)


class SuccessWrapper(gym.Wrapper):
    """Report whether the agent reached the stairs as info["is_success"].

    MiniHack already pays +1 and ends the episode there, so no bonus is added.
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        goal = self.unwrapped.StepStatus.TASK_SUCCESSFUL
        info["is_success"] = bool(info["end_status"] == goal)
        return obs, reward, terminated, truncated, info


def limit_steps(env):
    """Let Gymnasium stop the episode at NLE's step limit, not NLE itself.

    NLE reports its limit as terminated, as if the agent had failed. It also
    quits the game first, so the last observation is blank. PPO needs truncated
    and a real observation to estimate what the rest would have been worth.
    """
    limit = env.unwrapped._max_episode_steps
    env.unwrapped._max_episode_steps = limit + 1
    return gym.wrappers.TimeLimit(env, limit)


def make_env(render_mode=None, wall_penalty=False, env_id="MiniHack-Room-5x5-v0"):
    import minihack  # noqa: F401  (registers the environments; Linux only)

    env = gym.make(env_id, render_mode=render_mode)
    env = SuccessWrapper(SeedWrapper(limit_steps(env)))
    return WallPenaltyWrapper(env) if wall_penalty else env
