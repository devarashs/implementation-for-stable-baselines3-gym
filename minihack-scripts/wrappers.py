import gymnasium as gym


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
        # The arrays no longer describe the map once the episode has ended.
        if new_position == self.last_position and not (terminated or truncated):
            reward -= 0.1
        self.last_position = new_position
        return obs, reward, terminated, truncated, info


class SuccessWrapper(gym.Wrapper):
    """Report whether the agent reached the stairs as info["is_success"].

    MiniHack already pays +1 and ends the episode there, so no bonus is added.
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        goal = self.unwrapped.StepStatus.TASK_SUCCESSFUL
        info["is_success"] = bool(info["end_status"] == goal)
        return obs, reward, terminated, truncated, info


def make_env(render_mode=None, seed=0, wall_penalty=False):
    import minihack  # noqa: F401  (registers the environments; Linux only)

    env = gym.make("MiniHack-Room-5x5-v0", render_mode=render_mode)
    # NLE ignores reset(seed=...); its own generators are seeded separately.
    env.unwrapped.seed(core=seed, disp=seed, reseed=False)
    env = SuccessWrapper(env)
    return WallPenaltyWrapper(env) if wall_penalty else env
