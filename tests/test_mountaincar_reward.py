"""The evaluation reward must prefer finishing to rocking in the valley."""

from lessons.shaped_reward import finish, loiter, play_policy


def test_evaluation_ranks_finishing_first():
    # play_policy() takes the native return from the trainer's evaluation environment.
    finished, loitered = play_policy(finish), play_policy(loiter)
    assert finished["reached_flag"] and not loitered["reached_flag"]
    assert finished["native_return"] > 0 > loitered["native_return"]


def test_training_reward_ranks_loitering_first():
    # Why the shaped reward must not pick the best model.
    assert play_policy(loiter)["shaped_return"] > play_policy(finish)["shaped_return"]
