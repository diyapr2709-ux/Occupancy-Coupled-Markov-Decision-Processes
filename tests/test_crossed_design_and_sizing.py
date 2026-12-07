"""Power, variance components and the crossed interval (experiments/crossed_design.py), the dev sizing printout
(experiments/size_from_dev.py) and the comparator report audit (experiments/audit_comparator_report.py)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import audit_comparator_report as audit  # noqa: E402
import crossed_design as cd  # noqa: E402
import size_from_dev as sizing  # noqa: E402
from stats import t_quantile  # noqa: E402


@pytest.mark.parametrize("effect, seeds", [(0.2, 199), (0.5, 34), (0.8, 15), (1.0, 10)])
def test_seed_counts_match_the_published_one_sample_t_values(effect, seeds):
    # two-sided paired t-test at 0.05, power 0.8, standardised effect: the textbook (G*Power) sample sizes
    assert cd.seeds_for_power(effect, 1.0) == seeds


def test_t_test_power_matches_simulation():
    rng = np.random.default_rng(1)
    n, effect = 12, 0.7
    x = rng.normal(effect, 1.0, (100_000, n))
    t = x.mean(axis=1) / (x.std(axis=1, ddof=1) / math.sqrt(n))
    simulated = float(np.mean(np.abs(t) > t_quantile(0.975, n - 1)))
    assert cd.t_test_power(effect * math.sqrt(n), n - 1) == pytest.approx(simulated, abs=0.005)


def test_equivalence_power_matches_simulation():
    rng = np.random.default_rng(2)
    n, theta, sd, margin = 20, 0.002, 0.01, 0.01
    x = rng.normal(theta, sd, (100_000, n))
    mean, se = x.mean(axis=1), x.std(axis=1, ddof=1) / math.sqrt(n)
    crit = t_quantile(0.95, n - 1)
    simulated = float(np.mean((mean - crit * se > -margin) & (mean + crit * se < margin)))
    assert cd.equivalence_power(theta, sd, n, margin) == pytest.approx(simulated, abs=0.005)
    assert cd.seeds_for_equivalence(0.02, 0.01, 0.01) is None  # a true mean outside the margin is never equivalent


def test_components_recover_known_variances():
    rng = np.random.default_rng(3)
    seeds, episodes = 400, 200
    d = 0.1 + rng.normal(0, 0.3, (seeds, 1)) + rng.normal(0, 0.2, (1, episodes)) + rng.normal(0, 0.5, (seeds, episodes))
    parts = cd.components(d)
    assert parts["var_seed"] == pytest.approx(0.09, rel=0.2)
    assert parts["var_episode"] == pytest.approx(0.04, rel=0.3)
    assert parts["var_residual"] == pytest.approx(0.25, rel=0.05)


def test_without_episode_terms_the_crossed_interval_is_the_t_interval_over_seeds():
    rng = np.random.default_rng(4)
    d = np.repeat(rng.normal(0.01, 0.02, (15, 1)), 10, axis=1)
    parts = cd.components(d)
    assert parts["crossed_se"] == pytest.approx(parts["seed_only_se"], rel=1e-9)
    assert parts["df"] == pytest.approx(14)
    assert cd.crossed_seeds_for_power(0.01, parts, 10) == cd.seeds_for_power(0.01, math.sqrt(parts["var_seed"]))


def test_identical_runs_give_no_interval_and_no_seed_count():
    parts = cd.components(np.zeros((40, 10)))
    assert parts["crossed_se"] == 0.0 and parts["interval"] is None
    assert cd.seeds_for_power(0.01, 0.0) is None


def test_an_episode_term_wider_than_the_margin_makes_the_crossed_count_unreachable():
    parts = {"var_seed": 1e-6, "var_episode": 4e-4, "var_residual": 1e-6}  # SE floor 0.0063 at 10 episodes
    assert cd.crossed_seeds_for_power(0.01, parts, 10) is None
    assert cd.crossed_seeds_for_power(0.01, parts, 200) is not None


def training_report(seeds: int = 40, episodes: int = 10, learned_sac: int = 40) -> dict:
    rng = np.random.default_rng(5)
    runs = []
    for seed in range(seeds):
        base = 0.13 + rng.normal(0, 0.002, episodes)
        for variant, shift in (("oc-sac", -0.001), ("sac", 0.0)):
            runs.append({"variant": variant, "sigma": 0.0, "seed": seed,
                         "expected_failure_rate": (base + shift + rng.normal(0, 0.001, episodes)).tolist()})  # fmt: skip
    per = {v: {r["seed"]: np.mean(r["expected_failure_rate"]) for r in runs if r["variant"] == v} for v in ("oc-sac", "sac")}
    diffs = np.array([per["oc-sac"][s] - per["sac"][s] for s in range(seeds)])
    return {
        "args": {"tier": "dev", "seeds": list(range(seeds)), "quarters": 100, "class_sizes": [2, 2], "set": ["temperature=fixed"]},
        "runs": runs,
        "summary": {"0.0": {"oc-sac": {"runs_learned": seeds, "runs": seeds}, "sac": {"runs_learned": learned_sac, "runs": seeds},
                            "oc-sac minus sac (paired by seed)": {"mean": float(diffs.mean()), "std": float(diffs.std(ddof=1))}}},
    }  # fmt: skip


def test_sizing_reproduces_the_report_summary_and_sizes_the_cell():
    cell = sizing.cells(training_report())[0]
    result = sizing.size(cell)
    assert result["flags"] == [] and result["seeds"] == 40 and result["episodes"] == 10
    assert result["seeds_at_margin"] == cd.seeds_for_power(0.01, result["paired_sd"])


def test_sizing_refuses_a_cell_whose_summary_disagrees():
    report = training_report()
    report["summary"]["0.0"]["oc-sac minus sac (paired by seed)"]["mean"] += 1e-6
    with pytest.raises(sizing.SummaryMismatch):
        sizing.cells(report)


def test_sizing_sizes_nothing_for_a_non_learning_comparison():
    result = sizing.size(sizing.cells(training_report(learned_sac=3))[0])
    assert result["flags"] == ["comparison with a non-learning agent"]
    assert result["seeds_at_margin"] is None and result["crossed_seeds_at_margin"] is None


def test_sizing_main_writes_new_files_and_skips_small_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(sizing, "ROOT", tmp_path)
    big, small = tmp_path / "big.json", tmp_path / "small.json"
    big.write_text(json.dumps(training_report()))
    small.write_text(json.dumps(training_report(seeds=10)))
    assert sizing.main([str(big), str(small)]) == 0
    written = sorted((tmp_path / "runs" / "dev_protocol").iterdir())
    assert [p.suffix for p in written] == [".json", ".txt"]
    assert list(json.loads(written[0].read_text())["reports"]) == ["big.json"]


def comparator_pair() -> tuple[dict, dict]:
    reference = training_report(seeds=4)
    for run in reference["runs"]:
        run["argmax"] = {"expected_failure_rate": run["expected_failure_rate"]}
        run["parameter_sha256"] = {"initial": f"i{run['seed']}", "final": f"f{run['variant']}{run['seed']}"}
    reference["baselines"] = {"0.0": {"uniform": {"expected_failure_rate": [0.25] * 10}, "greedy": {"expected_failure_rate": [0.12] * 10}}}
    reference["evaluation_episode_seeds"] = list(range(10))
    comparators = {
        "variants": {"oc-sac": {}, "double-dqn": {}}, "args": {**reference["args"], "sigmas": [0.0]},
        "evaluation_episode_seeds": list(range(10)),
        "baselines": {"0.0": {"uniform": {"expected_failure_rate": [0.25] * 10}}},
        "runs": [r for r in reference["runs"] if r["variant"] == "oc-sac"]
        + [{**r, "variant": "double-dqn", "expected_failure_rate": [v - 0.01 for v in r["expected_failure_rate"]],
            "argmax": {"expected_failure_rate": [v - 0.01 for v in r["expected_failure_rate"]]}}
           for r in reference["runs"] if r["variant"] == "oc-sac"],
    }  # fmt: skip
    reference["args"]["sigmas"] = [0.0]
    return comparators, reference


def test_audit_finds_an_exact_reproduction_and_the_contrasts():
    comparators, reference = comparator_pair()
    rep = audit.reproduction(comparators, reference, 0.0)
    assert rep["max_abs_sampled"] == 0.0 and rep["final_hash_equal"] == 4 and rep["seeds_only_in_one"] == []
    rows = audit.contrasts(comparators, reference, 0.0)
    assert rows["double-dqn (comparators report) [sampled]"]["mean"] == pytest.approx(-0.01)
    assert rows["double-dqn (comparators report) [sampled]"]["episodes_other_lower"] == 10
    assert rows["greedy (reference report)"]["episodes"] == 10
    row = rows["greedy (reference report)"]  # the double-dqn rows are an exact shift: no spread, no interval
    assert row["crossed95"][0] < row["crossed90"][0] < row["mean"] < row["crossed90"][1] < row["crossed95"][1]


def test_audit_main_writes_new_files(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    comparators, reference = comparator_pair()
    (tmp_path / "c.json").write_text(json.dumps(comparators))
    (tmp_path / "r.json").write_text(json.dumps(reference))
    assert audit.main(["--comparators", str(tmp_path / "c.json"), "--reference", str(tmp_path / "r.json")]) == 0
    assert sorted(p.suffix for p in (tmp_path / "runs" / "results_critique").iterdir()) == [".json", ".txt"]


def test_coverage_check_writes_a_new_file_with_every_method(tmp_path, monkeypatch):
    import check_crossed_coverage as coverage

    monkeypatch.setattr(coverage, "ROOT", tmp_path)
    assert coverage.main(["--reps", "20"]) == 0
    text = next((tmp_path / "runs" / "results_critique").iterdir()).read_text()
    for method in ("t over seeds", "crossed (moments)", "two-level bootstrap"):
        assert text.count(method) == len(coverage.SETTINGS)


@pytest.mark.parametrize("probability, df, exact", [(0.2, 9, 5.380), (0.05, 9, 3.325), (0.95, 30, 43.773)])
def test_chi2_quantile_is_close_to_the_tabulated_values(probability, df, exact):
    assert cd.chi2_quantile(probability, df) == pytest.approx(exact, rel=0.01)


def test_the_episode_variance_bound_lies_above_the_estimate():
    rng = np.random.default_rng(6)
    d = rng.normal(0, 0.01, (40, 1)) + rng.normal(0, 0.02, (1, 10)) + rng.normal(0, 0.01, (40, 10))
    parts = cd.components(d)
    assert parts["var_episode"] < cd.episode_variance_upper(parts) < 4 * parts["var_episode"]


def test_stage1_reanalysis_reads_the_half_gap_threshold_with_its_interval(tmp_path, monkeypatch):
    import hashlib

    import reanalyse_noise_gap_stage1 as stage1

    monkeypatch.setattr(stage1, "ROOT", tmp_path)
    rng = np.random.default_rng(8)
    episodes = rng.normal(0, 0.01, 10)
    sampled = {s: 0.09 + episodes + rng.normal(0, 0.001, 10) for s in range(20)}
    dqn = {s: 0.077 + episodes + rng.normal(0, 0.001, 10) for s in range(20)}
    report = {"runs": [{"variant": "sac", "sigma": 0.2, "seed": s, "expected_failure_rate": v.tolist()} for s, v in sampled.items()]}
    comparators = {"runs": [{"variant": "double-dqn", "sigma": 0.2, "seed": s, "expected_failure_rate": v.tolist()} for s, v in dqn.items()]}
    sources = []
    for name, data in (("train_x.json", report), ("comparators_x.json", comparators)):
        (tmp_path / name).write_text(json.dumps(data))
        sources.append(f"{name} sha256 {hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()}")
    runs = [{"report": "train_x.json", "variant": "sac", "sigma": 0.2, "seed": s, "sampled": v.tolist(),
             "critic-greedy": (v - 0.012).tolist()} for s, v in sampled.items()]  # fmt: skip
    (tmp_path / "stage1.json").write_text(json.dumps({"sources": sources, "runs": runs}))
    assert stage1.main([str(tmp_path / "stage1.json")]) == 0
    text = next((tmp_path / "runs" / "results_critique").iterdir()).read_text()
    assert "sampled reproduces the report to 0.0e+00" in text
    # gap 0.013, critic-greedy 0.012 better than sampled: more than half closed, still 0.001 behind Double-DQN
    assert "gap to close" in text and "half the gap closed: established" in text and "critic-greedy still behind" in text


def test_per_seed_tails_names_the_seeds_that_carry_a_mean(tmp_path, monkeypatch):
    import per_seed_tails as tails

    monkeypatch.setattr(tails, "ROOT", tmp_path)
    runs = [{"variant": v, "sigma": 0.0, "seed": s, "expected_failure_rate": [0.13 + (0.07 if v == "sac" and s == 3 else 0.0) + 0.0001 * s]}
            for v in ("oc-sac", "sac") for s in range(20)]  # fmt: skip
    report = {"runs": runs, "baselines": {"0.0": {"uniform": {"expected_failure_rate": [0.25]},
                                                  "oracle[replans every quarter]": {"expected_failure_rate": [0.12]}}}}  # fmt: skip
    (tmp_path / "r.json").write_text(json.dumps(report))
    assert tails.main([str(tmp_path / "r.json")]) == 0
    text = next((tmp_path / "runs" / "results_critique").iterdir()).read_text()
    assert "beyond 3 MAD of the median: seed 3 +0.0700\n" in text and "runs above 0.5 (learned): 19" in text


@pytest.mark.parametrize(
    "learned, crossed90, expected",
    [((38, 40), [-0.004, 0.004], "the offset explains ZB"),
     ((34, 40), [-0.004, 0.004], "undetermined"),
     ((38, 40), [-0.004, 0.012], "undetermined"),
     ((28, 36), [0.001, 0.009], "not explained by the offset"),
     ((20, 40), None, "not explained by the offset")],
)  # fmt: skip
def test_the_agents_zb0_rule(learned, crossed90, expected):
    import read_equal_class_control as zb0

    assert zb0.agent_rule(*learned, crossed90) == expected


def test_the_analysts_zb0_rule_needs_both_intervals_to_contain_zero():
    import read_equal_class_control as zb0

    assert zb0.analyst_rule([-0.001, 0.002], [-0.002, 0.003]).startswith("identity holds")
    assert zb0.analyst_rule([0.001, 0.002], [-0.002, 0.003]).startswith("defect")
    assert zb0.analyst_rule([-0.001, 0.002], [0.0005, 0.003]).startswith("defect")


def test_equal_class_control_main_prints_both_rules_at_each_noise_level(tmp_path, monkeypatch):
    import read_equal_class_control as zb0

    monkeypatch.setattr(zb0, "ROOT", tmp_path)
    rng = np.random.default_rng(9)
    episodes = rng.normal(0, 0.005, 10)
    runs = [{"variant": v, "sigma": sigma, "seed": s, "expected_failure_rate": (0.16 + episodes + rng.normal(0, 0.002, 10)).tolist()}
            for sigma in (0.0, 0.2) for s in range(40) for v in ("oc-sac", "sac")]  # fmt: skip
    agent = {"runs_learned": 40, "runs": 40}
    base = {"uniform": {"expected_failure_rate": [0.2] * 10}, "oracle[replans every quarter]": {"expected_failure_rate": [0.13] * 10}}
    report = {"args": {"class_sizes": [4, 4, 4, 4, 4], "set": ["temperature=fixed", "alpha=0.3", "critic_entropy=0"], "quarters": 24000},
              "runs": runs, "summary": {k: {"oc-sac": agent, "sac": agent} for k in ("0.0", "0.2")},
              "baselines": {k: base for k in ("0.0", "0.2")}}  # fmt: skip
    (tmp_path / "zb0.json").write_text(json.dumps(report))
    assert zb0.main([str(tmp_path / "zb0.json")]) == 0
    text = next((tmp_path / "runs" / "results_critique").iterdir()).read_text()
    assert text.count("governing rule (C-14") == 2 and text.count("superseded 09:40 rule") == 2
    assert "(it read noise 0 only; descriptive here)" in text and "exact McNemar p 1" in text


@pytest.mark.parametrize("only_first, only_second, expected", [(0, 0, 1.0), (0, 6, 2 / 64), (2, 8, 2 * 56 / 1024), (5, 5, 1.0)])
def test_exact_mcnemar(only_first, only_second, expected):
    import read_equal_class_control as zb0

    assert zb0.mcnemar_exact(only_first, only_second) == pytest.approx(expected)


def test_value_of_coupling_reanalysis_pairs_views_and_scores_diverged_runs_as_uniform(tmp_path, monkeypatch):
    import reanalyse_value_of_coupling_ablation as vc

    monkeypatch.setattr(vc, "ROOT", tmp_path)
    rng = np.random.default_rng(10)
    runs = []
    for cell, gap in (("0.8:1", 0.03), ("0.0:0", 0.0)):
        lam, delay = cell.split(":")
        for seed in range(6):
            base = 0.15 + rng.normal(0, 0.002, 4)
            runs.append({"view": "full", "variant": "sac", "lam": float(lam), "delay": float(delay), "sigma": 0.0, "seed": seed,
                         "expected_failure_rate": base.tolist()})  # fmt: skip
            plain = {"view": "plain-mdp", "variant": "sac", "lam": float(lam), "delay": float(delay), "sigma": 0.0, "seed": seed,
                     "expected_failure_rate": (base + gap).tolist()}  # fmt: skip
            if cell == "0.8:1" and seed == 0:
                plain["diverged"] = "loss is not finite"
            runs.append(plain)
    base = {"uniform": {"expected_failure_rate": [0.25] * 4}, "oracle[replans every quarter]": {"expected_failure_rate": [0.12] * 4}}
    report = {"args": {"cells": ["0.8:1", "0:0"], "sigmas": [0.0]}, "runs": runs,
              "baselines": {"0.0": {"0.8:1": base, "0.0:0": base}}}  # fmt: skip
    (tmp_path / "ablation_x.json").write_text(json.dumps(report))
    assert vc.main([str(tmp_path / "ablation_x.json")]) == 0
    text = next((tmp_path / "runs" / "results_critique").iterdir()).read_text()
    assert "diverged full 0, plain 1, scored as uniform" in text
    assert "cell 0.0:0: d +0.00000" in text and "change of the gap 0.8:1 minus 0.0:0" in text


def _split_report(critic_entropy: bool, oc_shift: float, learned_sac: int = 30, init_tag: str = "i") -> dict:
    rng = np.random.default_rng(11 if critic_entropy else 12)
    episodes = rng.normal(0, 0.003, 10)
    runs = []
    for seed in range(30):
        seed_effect = rng.normal(0, 0.002)
        for variant, shift in (("oc-sac", oc_shift), ("sac", 0.0)):
            runs.append({"variant": variant, "sigma": 0.0, "seed": seed,
                         "parameter_sha256": {"initial": f"{init_tag}{variant}{seed}"},
                         "expected_failure_rate": (0.14 + episodes + seed_effect + shift + rng.normal(0, 0.0005, 10)).tolist()})  # fmt: skip
    base = {"uniform": {"expected_failure_rate": [0.25] * 10}, "oracle[replans every quarter]": {"expected_failure_rate": [0.12] * 10}}
    return {"args": {"sigmas": [0.0], "set": ["temperature=fixed", "alpha=0.3"] + ([] if critic_entropy else ["critic_entropy=0"])},
            "evaluation_episode_seeds": list(range(10)), "platform_fingerprint": "fp", "runs": runs, "baselines": {"0.0": base},
            "summary": {"0.0": {"oc-sac": {"runs_learned": 30, "runs": 30}, "sac": {"runs_learned": learned_sac, "runs": 30}}}}  # fmt: skip


@pytest.mark.parametrize(
    "z_shift, zk_shift, expected",
    [(-0.004, -0.004, "actor-space"), (-0.004, 0.0, "critic-side"), (-0.006, -0.003, "both the actor"), (0.0, 0.0, "neither part")],
)  # fmt: skip
def test_critic_split_attributes_the_gap(z_shift, zk_shift, expected):
    import read_critic_split as split

    pair = split.read_pair(_split_report(True, z_shift), _split_report(False, zk_shift), 0.0)
    assert pair["joint"].startswith(expected)


def test_critic_split_withholds_attribution_with_a_non_learning_agent_and_refuses_unequal_weights(tmp_path, monkeypatch):
    import read_critic_split as split

    pair = split.read_pair(_split_report(True, -0.004, learned_sac=10), _split_report(False, -0.004), 0.0)
    assert pair["joint"] == "comparison with a non-learning agent: nothing attributed"
    monkeypatch.setattr(split, "ROOT", tmp_path)
    (tmp_path / "z.json").write_text(json.dumps(_split_report(True, -0.004)))
    (tmp_path / "zk.json").write_text(json.dumps(_split_report(False, -0.004, init_tag="other")))
    assert split.main(["--with-critic-entropy", str(tmp_path / "z.json"), "--without-critic-entropy", str(tmp_path / "zk.json")]) == 0
    assert "NOT READ: the validity check failed" in next((tmp_path / "runs" / "results_critique").iterdir()).read_text()
