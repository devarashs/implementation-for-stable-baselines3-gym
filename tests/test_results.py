"""Every row of the results table must match the raw scores it links to."""

import json
import re
from pathlib import Path
from statistics import mean

import gymnasium as gym

REPORTS = Path(__file__).parent.parent / "work-report"


def test_results_table_matches_the_raw_scores():
    rows = re.findall(
        r"^\|(.+)\| \[.+\]\((.+\.json)\) \|$", (REPORTS / "README.md").read_text(), re.MULTILINE
    )
    linked = {(REPORTS / link).resolve() for _, link in rows}
    assert linked == {p.resolve() for p in REPORTS.parent.glob("results/*.json")}

    for cells, link in rows:
        record = json.loads((REPORTS / link).read_text())
        score = mean(record["returns"])
        threshold = gym.spec(record["environment"]).reward_threshold
        assert [cell.strip() for cell in cells.split("|")] == [
            record["environment"],
            f"{record['training_steps']:,}",
            str(record["training_seed"]),
            f"{score:.1f}",
            f"{threshold:g}",
            "yes" if score >= threshold else "no",
        ]
