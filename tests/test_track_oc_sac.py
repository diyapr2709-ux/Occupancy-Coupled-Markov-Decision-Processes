"""The OC-SAC tracker reads both report kinds, states d as OC-SAC minus the comparator, and never overwrites."""

import json

import pytest

import experiments.track_oc_sac as track


def training_report() -> dict:
    agent = {
        "expected_failure_rate": {"mean": 0.13, "ci95": 0.001}, "runs_learned": 2, "runs": 2, "diverged": 0,
        "share_of_replanner_gain": {"mean": 0.96}, "policy_entropy": {"action": 1.2, "within_class": 1.0},
        "alpha_at_evaluation": {"mean": 0.1}, "critic": {"critic_choice_regret": 0.01, "actor_choice_regret": 0.02, "value_bias": -0.5},
    }  # fmt: skip
    runs = [{"variant": v, "sigma": 0.0, "seed": s, "learning_curve": [0.3, 0.2, 0.15, 0.14, 0.13, 0.13, 0.13, 0.13]}
            for v in ("oc-sac", "sac") for s in (0, 1)]  # fmt: skip
    return {
        "args": {"tier": "dev", "class_sizes": [2, 2], "quarters": 100, "seeds": [0, 1], "set": ["temperature=fixed", "alpha=0.1"]},
        "platform": "local", "runs": runs,
        "summary": {"0.0": {"oc-sac": agent, "sac": agent,
                            "oc-sac minus sac (paired by seed)": {"mean": -0.002, "ci95": 0.001},
                            "paired comparison": {"probability_oc_sac_fails_less": 0.8}}},
    }  # fmt: skip


def comparator_report() -> dict:
    return {
        "variants": {"oc-sac": {}, "mech-sac": {}},
        "args": {"tier": "dev", "reference": "oc-sac", "class_sizes": [2, 2], "quarters": 100, "seeds": [0, 1]},
        "summary": {"0.0": {"oc-sac": {"mean": 0.14, "runs_learned": 2, "runs": 2, "diverged": 0},
                            "mech-sac": {"mean": 0.15, "runs_learned": 2, "runs": 2, "diverged": 0},
                            "mech-sac minus oc-sac (paired by seed)": {"mean": 0.01, "ci95": [0.004, 0.016]}}},
    }  # fmt: skip


def test_training_row_reads_signals_and_class_entropy(tmp_path):
    rows = track.training_rows(tmp_path / "t.json", training_report())
    assert len(rows) == 1
    row = rows[0]
    assert row["reading"] == "lower"
    assert row["oc-sac"]["class_entropy"] == pytest.approx(0.2)
    assert row["oc-sac"]["learning_curve"] == {"quarter": 0.2, "half": 0.14, "end": 0.13}


def test_comparator_row_flips_the_sign_to_oc_sac_minus_comparator(tmp_path):
    row = track.comparator_rows(tmp_path / "c.json", comparator_report())[0]
    assert row["comparator"] == "mech-sac"
    assert row["d_mean"] == pytest.approx(-0.01)
    assert row["d_interval"] == [-0.016, -0.004]
    assert row["reading"] == "lower"


def test_a_report_without_both_agents_is_skipped(tmp_path):
    report = training_report()
    report["runs"] = [r for r in report["runs"] if r["variant"] == "oc-sac"]
    assert track.training_rows(tmp_path / "t.json", report) == []


def test_main_writes_new_files_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(track, "ROOT", tmp_path)
    source = tmp_path / "t.json"
    source.write_text(json.dumps(training_report()))
    assert track.main([str(source)]) == 0
    written = sorted((tmp_path / "runs" / "oc_sac_tracker").iterdir())
    assert [p.suffix for p in written] == [".json", ".md"]
    with pytest.raises(FileExistsError):
        with open(written[1], "x"):
            pass
