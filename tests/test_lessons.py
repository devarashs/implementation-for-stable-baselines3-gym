"""The tables in the lessons must match the raw data they are based on."""

import json
import re
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).parent.parent
DATA = ROOT / "lessons" / "data"


def page(name):
    return (ROOT / "lessons" / name).read_text(encoding="utf-8")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table_rows(text, columns):
    """Return the body rows of the only table with these column names."""
    header = "| " + " | ".join(columns) + " |\n"
    body = text.split(header)[1].split("\n\n")[0]
    return [re.split(r"\s*\|\s*", line.strip("| ")) for line in body.splitlines()[1:]]


def test_shaped_reward_tables():
    text = page("1-shaped-reward.md")
    records = [load(DATA / f"shaped_reward-seed{seed}.json") for seed in range(3)]

    columns = ["Policy", "Reaches the flag", "Native return", "Shaped return"]
    policies = table_rows(text, columns)
    for row, name in zip(policies, ["finish", "loiter"], strict=True):
        policy = records[0]["policies"][name]
        reached = "yes" if policy["reached_flag"] else "no"
        returns = [f"{policy[key]:.1f}" for key in ("native_return", "shaped_return")]
        assert row[1:] == [reached, *returns]

    expected = [
        [
            str(record["training_seed"]),
            f"{checkpoint['steps']:,}",
            f"{checkpoint['reached_flag']} of 5",
            f"{mean(checkpoint['native_returns']):.1f}",
            f"{mean(checkpoint['shaped_returns']):.1f}",
        ]
        for record in records
        for checkpoint in record["checkpoints"]
    ]
    columns = ["Seed", "Steps", "Reached the flag", "Native return", "Shaped return"]
    assert table_rows(text, columns) == expected


def test_wall_penalty_tables():
    text = page("2-wall-penalty.md")
    record = load(DATA / "wall_penalty.json")

    rows = table_rows(
        text,
        ["Move", "Broken: free", "Broken: into a wall", "Fixed: free", "Fixed: into a wall"],
    )
    for moves, *charges in rows:
        for move in moves.split(", "):
            measured = [
                record[penalty]["charge_per_move"][move][kind]
                for penalty in ("broken", "fixed")
                for kind in ("free", "blocked")
            ]
            assert [float(charge) for charge in charges] == measured

    expected = [
        [
            penalty.capitalize(),
            str(run["seed"]),
            "yes" if run["reached_goal"] else "no",
            ", ".join(run["path"]),
        ]
        for penalty in ("broken", "fixed")
        for run in record[penalty]["runs"]
    ]
    assert table_rows(text, ["Penalty", "Seed", "Reached the goal", "Path"]) == expected


def test_lucky_seed_numbers():
    text = page("3-lucky-seed.md")
    files = [ROOT / "results" / f"cartpole-seed{seed}.json" for seed in range(5)]
    files += [DATA / f"cartpole-seed{seed}.json" for seed in range(5, 10)]
    scores = [mean(load(file)["returns"]) for file in files]

    rows = table_rows(text, ["Seed", "Mean return"])
    assert rows == [[str(seed), f"{score:.1f}"] for seed, score in enumerate(scores)]
    assert f"the mean is {mean(scores):.1f}" in text
    assert f"standard deviation is {stdev(scores):.1f}" in text
    assert f"0 to 4 average {mean(scores[:5]):.1f}" in text
    assert f"5 to 9 average {mean(scores[5:]):.1f}" in text
    assert sum(score >= 475 for score in scores) == 2
