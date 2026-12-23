"""Pin what each script passes to Stable-Baselines3, so a change is a decision."""

import importlib
import sys
from types import SimpleNamespace

import pytest
from test_minihack_wrappers import FakeRoom

import common

DQN = {
    "batch_size": 64,
    "gamma": 0.99,
    "train_freq": 1,
    "target_update_interval": 500,
    "exploration_fraction": 0.3,
    "exploration_final_eps": 0.05,
}

# name: algorithm, policy, default steps, steps between evaluations, hyperparameters.
# Anything not listed here is left at the Stable-Baselines3 default.
SETTINGS = {
    "acrobot": (
        "DQN",
        "MlpPolicy",
        1_000_000,
        10_000,
        DQN | {"learning_rate": 1e-3, "buffer_size": 50_000, "learning_starts": 5_000},
    ),
    "cartpole": ("PPO", "MlpPolicy", 10_000, 2_000, {}),
    "lunarlander": (
        "DQN",
        "MlpPolicy",
        1_000_000,
        10_000,
        DQN | {"learning_rate": 1e-4, "buffer_size": 100_000, "learning_starts": 10_000},
    ),
    "minihack": (
        "PPO",
        "MultiInputPolicy",
        1_000_000,
        10_000,
        {
            "policy_kwargs": {"net_arch": [128, 128]},
            "n_steps": 4096,
            "batch_size": 128,
            "gae_lambda": 0.95,
            "gamma": 0.99,
            "n_epochs": 5,
            "learning_rate": 5e-5,
            "clip_range": 0.1,
            "ent_coef": 0.01,
        },
    ),
    "mountaincar": (
        "DQN",
        "MlpPolicy",
        1_000_000,
        10_000,
        DQN
        | {
            "learning_rate": 1e-3,
            "buffer_size": 50_000,
            "learning_starts": 10_000,
            "tau": 1.0,
            "max_grad_norm": 10,
        },
    ),
    "mountaincar-continuous": (
        "SAC",
        "MlpPolicy",
        500_000,
        5_000,
        {
            "learning_rate": 5e-4,
            "batch_size": 256,
            "buffer_size": 100_000,
            "learning_starts": 10_000,
            "ent_coef": "auto_0.5",
            "train_freq": 1,
            "gradient_steps": 2,
            "gamma": 0.98,
            "tau": 0.02,
            "policy_kwargs": {"net_arch": {"pi": [256, 256], "qf": [256, 256]}},
        },
    ),
}


@pytest.mark.parametrize("name", SETTINGS)
def test_training_settings(name, monkeypatch, tmp_path):
    algorithm, policy, steps, eval_freq, hyperparameters = SETTINGS[name]
    train = importlib.import_module(f"{name}-scripts.train")
    seen = SimpleNamespace(wall_penalty=[])

    class Recorder:
        def __init__(self, policy, env, **settings):
            seen.policy, seen.settings = policy, settings

        def learn(self, total_timesteps, callback):
            seen.steps = total_timesteps
            seen.evaluation = callback[0] if isinstance(callback, list) else callback

        def save(self, path):
            pass

    def fake_make_env(wall_penalty=False):
        seen.wall_penalty.append(wall_penalty)
        return FakeRoom(start=(0, 0))

    monkeypatch.setattr(train, algorithm, Recorder)
    if name == "minihack":
        monkeypatch.setattr(train, "make_env", fake_make_env)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--seed", "7"])
    train.main()

    for housekeeping in ("verbose", "tensorboard_log"):
        seen.settings.pop(housekeeping)
    assert seen.settings == hyperparameters | {"seed": 7}
    assert (seen.policy, seen.steps) == (policy, steps)

    evaluation = seen.evaluation
    assert (evaluation.eval_freq, evaluation.n_eval_episodes) == (eval_freq, 5)
    assert evaluation.deterministic is True
    assert evaluation.eval_env.envs[0].unwrapped.np_random_seed == 8
    # MiniHack trains with the wall penalty and is judged without it.
    assert seen.wall_penalty == ([True, False] if name == "minihack" else [])


def test_play_acts_deterministically(monkeypatch, tmp_path):
    choices = []

    class Agent:
        @classmethod
        def load(cls, path):
            return cls()

        def predict(self, obs, deterministic=False):
            choices.append(deterministic)
            return 0, None

    model = tmp_path / "model.zip"
    model.touch()
    monkeypatch.setattr(sys, "argv", ["play", "--no-render", "--episodes", "1"])
    common.play(Agent, lambda render_mode: FakeRoom(start=(3, 4), goal=(3, 0)), model)
    assert choices == [True] * 4
