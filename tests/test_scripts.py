"""Train each agent briefly, then play the model its trainer saved."""

import numpy as np
import pytest
from stable_baselines3 import PPO

NAMES = ["acrobot", "cartpole", "lunarlander", "mountaincar", "mountaincar-continuous"]


@pytest.mark.parametrize("name", NAMES)
def test_play_loads_what_train_saves(run, name):
    # Just past learning_starts and the first evaluation at 10,000 steps.
    trained = run(f"{name}-scripts.train", "--timesteps", 10_200)
    assert trained.returncode == 0, trained.stderr

    command = (f"{name}-scripts.play", "--no-render", "--episodes", 2, "--seed", 3)
    played = run(*command)
    assert played.returncode == 0, played.stderr
    assert "Mean return over 2 episodes" in played.stdout
    assert run(*command).stdout == played.stdout


def test_continuous_mountaincar_logs_native_evaluation_returns(run):
    log = run.workdir / "mountaincar-continuous-scripts/logs/eval/evaluations.npz"
    if not log.exists():
        pytest.skip("needs the mountaincar-continuous training test")
    # Speed bonuses made even an untrained agent score above 100, the native maximum.
    assert np.load(log)["results"].max() <= 100


def test_play_without_a_model_says_what_to_do(run, tmp_path):
    result = run("cartpole-scripts.play", "--no-render", cwd=tmp_path)
    assert result.returncode == 2
    assert "run the matching train script first" in result.stderr


def test_the_seed_decides_the_result(run, tmp_path):
    def weights(folder, seed):
        cwd = tmp_path / folder
        cwd.mkdir()
        result = run("cartpole-scripts.train", "--timesteps", 2048, "--seed", seed, cwd=cwd)
        assert result.returncode == 0, result.stderr
        policy = PPO.load(cwd / "models/ppo_cartpole").policy
        return np.concatenate([p.detach().numpy().ravel() for p in policy.parameters()])

    first = weights("first", seed=1)
    assert np.array_equal(first, weights("again", seed=1))
    assert not np.array_equal(first, weights("other", seed=2))
