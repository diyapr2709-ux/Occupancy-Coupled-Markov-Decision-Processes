"""The matched-temperature printout keeps the t-interval reading and adds the non-learning and borderline qualifiers."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import summarise_matched_dev as matched  # noqa: E402


def agent(learned: int) -> dict:
    return {"expected_failure_rate": {"mean": 0.13, "ci95": 0.001}, "runs_learned": learned, "runs": 40, "diverged": 0}


@pytest.mark.parametrize(
    "learned, bootstrap, expected",
    [(40, [-0.004, -0.001], []),
     (0, [-0.004, -0.001], ["comparison with a non-learning agent"]),
     (40, [-0.005, 0.001], ["borderline: t-interval and two-level bootstrap disagree"]),
     (20, None, [])],
)  # fmt: skip
def test_qualifiers(learned, bootstrap, expected):
    assert matched.qualifiers(agent(40), agent(learned), -0.002, 0.001, bootstrap) == expected


def test_main_prints_the_reading_with_its_qualifiers_into_a_new_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(matched, "ROOT", tmp_path)
    report = {"args": {"quarters": 100, "seeds": list(range(40)), "set": ["temperature=fixed", "alpha=1"]},
              "summary": {"0.0": {"oc-sac": agent(40), "sac": agent(0),
                                  "oc-sac minus sac (paired by seed)": {"mean": -0.004, "ci95": 0.0003},
                                  "paired comparison": {"two_level_bootstrap_ci95_of_mean_difference": [-0.008, 0.0002]}}}}  # fmt: skip
    source = tmp_path / "r.json"
    source.write_text(json.dumps(report))
    matched.main([str(source)])
    text = next((tmp_path / "runs" / "dev_protocol").iterdir()).read_text()
    assert "-> lower [comparison with a non-learning agent] [borderline: t-interval and two-level bootstrap disagree]" in text
