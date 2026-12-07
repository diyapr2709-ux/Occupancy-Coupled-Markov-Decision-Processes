"""The OC-SAC tracker reads both report kinds, states d as OC-SAC minus the comparator, withholds verdicts from untuned
comparators, flags rows that need qualifying, and never overwrites."""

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


def comparator_report(other: str = "mech-sac") -> dict:
    return {
        "variants": {"oc-sac": {}, other: {}},
        "args": {"tier": "dev", "reference": "oc-sac", "class_sizes": [2, 2], "quarters": 100, "seeds": [0, 1]},
        "summary": {"0.0": {"oc-sac": {"mean": 0.14, "runs_learned": 2, "runs": 2, "diverged": 0},
                            other: {"mean": 0.15, "runs_learned": 2, "runs": 2, "diverged": 0},
                            f"{other} minus oc-sac (paired by seed)": {"mean": 0.01, "ci95": [0.004, 0.016]}}},
    }  # fmt: skip


def test_training_row_reads_signals_and_class_entropy(tmp_path):
    rows = track.training_rows(tmp_path / "t.json", training_report())
    assert len(rows) == 1
    row = rows[0]
    assert row["reading"] == "lower"
    assert row["oc-sac"]["class_entropy"] == pytest.approx(0.2)
    assert row["oc-sac"]["learning_curve"] == {"quarter": 0.2, "half": 0.14, "end": 0.13}


def test_comparator_row_flips_the_sign_to_oc_sac_minus_comparator(tmp_path):
    row = track.comparator_rows(tmp_path / "c.json", comparator_report("sac"))[0]
    assert row["comparator"] == "sac"
    assert row["d_mean"] == pytest.approx(-0.01)
    assert row["d_interval"] == [-0.016, -0.004]
    assert row["reading"] == "lower"
    assert row["flags"] == []


@pytest.mark.parametrize("other", ["mech-sac", "hybrid-sac", "state-sac", "double-dqn", "m-dqn", "ppo"])
def test_an_untuned_comparator_gets_no_verdict(tmp_path, other):
    row = track.comparator_rows(tmp_path / "c.json", comparator_report(other))[0]
    assert row["reading"] == "untuned, not a parity comparison"
    assert row["d_mean"] == pytest.approx(-0.01)  # the numbers stay in the table; only the verdict is withheld


def test_a_comparison_with_a_non_learning_agent_is_flagged(tmp_path):
    report = training_report()
    report["summary"]["0.0"]["sac"] = {**report["summary"]["0.0"]["sac"], "runs_learned": 0}
    row = track.training_rows(tmp_path / "t.json", report)[0]
    assert row["reading"] == "lower"
    assert "comparison with a non-learning agent" in row["flags"]
    report["summary"]["0.0"]["sac"]["runs_learned"] = 1  # one of two: half the runs learned is enough
    assert track.training_rows(tmp_path / "t.json", report)[0]["flags"] == []


def test_a_missing_learned_count_is_flagged_not_assumed(tmp_path):
    report = training_report()
    del report["summary"]["0.0"]["oc-sac"]["runs_learned"]
    assert "runs learned not recorded" in track.training_rows(tmp_path / "t.json", report)[0]["flags"]


@pytest.mark.parametrize("boot, borderline", [([-0.004, -0.0005], False), ([-0.005, 0.001], True)])
def test_borderline_when_t_interval_and_bootstrap_disagree(tmp_path, boot, borderline):
    report = training_report()
    report["summary"]["0.0"]["paired comparison"]["two_level_bootstrap_ci95_of_mean_difference"] = boot
    row = track.training_rows(tmp_path / "t.json", report)[0]
    assert row["d_two_level_bootstrap"] == boot
    assert ("borderline: t-interval and two-level bootstrap disagree" in row["flags"]) is borderline


def test_identical_runs_and_a_heuristic_beating_the_replanner_are_flagged(tmp_path):
    report = training_report()
    summary = report["summary"]["0.0"]
    summary["oc-sac minus sac (paired by seed)"] = {"mean": 0.0, "std": 0.0, "ci95": 0.0}
    summary["baselines"] = {"uniform": {"mean": 0.26}, "greedy": {"mean": 0.07}, "oracle[one drug per quarter]": {"mean": 0.0899},
                            "oracle[replans every quarter]": {"mean": 0.09}}  # fmt: skip
    row = track.training_rows(tmp_path / "t.json", report)[0]
    assert row["reading"] == "no evidence"
    assert "d = 0 on every seed" in row["flags"]
    assert "a heuristic beats the replanner (greedy 0.0700 against 0.0900)" in row["flags"]
    summary["baselines"]["greedy"]["mean"] = 0.17  # a planner variant below the replanner is not a heuristic
    assert not any(f.startswith("a heuristic") for f in track.training_rows(tmp_path / "t.json", report)[0]["flags"])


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


def test_the_occupancy_form_and_a_non_one_hot_matrix_are_flagged(tmp_path):
    report = training_report()
    report["args"]["set"] = ["temperature=fixed", "alpha=0.1", "entropy_of=occupancy"]
    report["instance"] = {"cross_resistance": [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]}
    row_flags = track.training_rows(tmp_path / "t.json", report)[0]["flags"]
    assert "occupancy form: unruled PRE-EMPTS hit (DAC), descriptive only" in row_flags
    assert "non-one-hot C: pushforward normalisation defect" in row_flags
    report["instance"] = {"cross_resistance": [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]}
    assert "non-one-hot C: pushforward normalisation defect" not in track.training_rows(tmp_path / "t.json", report)[0]["flags"]


def test_the_crossed_interval_is_computed_from_the_runs_and_flags_an_episode_conditional_row(tmp_path):
    import numpy as np

    rng = np.random.default_rng(0)
    episodes = rng.normal(0, 0.02, 10)  # an episode effect shared by every seed of OC-SAC, absent from SAC
    runs = [{"variant": v, "sigma": 0.0, "seed": s,
             "expected_failure_rate": (0.13 + (episodes - 0.002 if v == "oc-sac" else 0) + rng.normal(0, 0.0002, 10)).tolist()}
            for v in ("oc-sac", "sac") for s in range(20)]  # fmt: skip
    report = training_report()
    report["runs"] = runs
    report["summary"]["0.0"]["oc-sac minus sac (paired by seed)"] = {"mean": -0.002 + float(episodes.mean()), "ci95": 0.0001}
    row = track.training_rows(tmp_path / "t.json", report)[0]
    assert row["d_crossed95"][0] < row["d_mean"] < row["d_crossed95"][1]
    assert (row["d_crossed95"][1] - row["d_crossed95"][0]) / 2 > 10 * row["d_ci95"]
    assert row["reading"] in ("lower", "higher")  # the t-interval over seeds holds the episodes fixed and separates
    assert "episode-conditional: t-interval and crossed interval disagree" in row["flags"]
