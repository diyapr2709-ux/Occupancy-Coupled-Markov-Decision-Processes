"""Line B's val selection on synthetic val reports: the noise-0 rule, every run counted, the floor and the resolution, the no-c
rows, the matched curve, the matched arms, the bias bound, the sizing, the test launches, parity of the two tables, the pins and
the refusals."""

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
SEEDS = list(range(100, 110))
U, R = {0.0: 0.40, 0.2: 0.45}, {0.0: 0.30, 0.2: 0.35}
FP = "a" * 64
LENGTH = 24_000
STEP1 = {"design": "2026-11-30", "verdict": "CONVERGED", "length": LENGTH, "failed": False}
CHI2_020_9 = 5.380053  # the 0.20 quantile of chi-square with 9 degrees of freedom, from published tables
COMMIT = "c" * 40
CODE = {"commit": COMMIT, "dirty": False, "val_selection_sha256": "1" * 64, "score_line_b_sha256": "2" * 64, "train_agent_sha256": "3" * 64}
RANGES = {"oc-sac": {"floor": 0.0, "maximum": math.log(5)}, "sac": {"floor": 0.0, "maximum": math.log(20)}}  # class and drug entropy on (8, 5, 4, 2, 1)
SPENT = {"oc-sac": {"action": 1.5, "within_class": 0.5}, "sac": {"action": 2.0, "within_class": 0.5}}  # own entropy 1.0 and 2.0
PROBE = {"_path": "train_probe_f0_24000.json", "platform": "hpc-a", "runs": [{"host": {"fingerprint": {"platform_fingerprint": FP}}}] * 2}


@pytest.fixture
def vs():
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        import val_selection
    finally:
        sys.path.remove(str(EXPERIMENTS))
    return val_selection


def _cfg(cell, variant):
    return {"total_quarters": LENGTH, "learning_starts": 1_000, "alpha_lr": 2e-3, "log_alpha_range": [-12.0, 2.0],
            "entropy": "pushforward" if variant == "oc-sac" else "action", "drug_embedding": "mechanism" if cell["condition"] == "c-given" else "one_hot",
            "temperature": cell["temperature"], "alpha": cell.get("alpha", 0.0), "target_fraction": cell.get("target_fraction", 0.89),
            "critic_entropy": cell.get("critic_entropy", 1.0), "reward_scale": 10.0}  # fmt: skip


def _report(cell, rate, name):
    """One val report; rate(variant, sigma, seed) is a run's failure rate, or None for a diverged run."""
    runs = []
    for sigma in (0.0, 0.2):
        for seed in SEEDS:
            for job, variant in enumerate(("oc-sac", "sac"), start=1):
                host = {"pid": 5_000 + seed + int(100 * sigma), "job_in_process": job, "cpu": "x",
                        "fingerprint": {"platform_fingerprint": FP, "arithmetic_canary": {"size": "full"}}}  # fmt: skip
                run = {"variant": variant, "sigma": sigma, "seed": seed, "host": host, "fingerprint_matches_launch": True}
                value = rate(variant, sigma, seed)
                if value is None:
                    run |= {"diverged": "critic loss is not finite (nan); training diverged", "diverged_at_decision": 2_000}
                else:
                    run |= {"expected_failure_rate": [value, value], "alpha_path": [0.05, 0.01 + 0.001 * (seed - 100)],
                            "entropy_range": dict(RANGES[variant]), "policy_entropy": dict(SPENT[variant])}  # fmt: skip
                runs.append(run)
    return {"_path": name, "report_schema": 3, "condition": cell["condition"], "platform": "hpc-a", "platform_fingerprint": FP,
            "args": {"tier": "val", "sigmas": [0.0, 0.2], "seeds": SEEDS, "delay": None, "lam": None, "episodes": 2},
            "git": {"commit": COMMIT, "dirty": False, "code_diff_sha256": None}, "evaluation_episode_seeds": [7, 8],
            "class_structure": {"class_sizes": [8, 5, 4, 2, 1]}, "sac_config": {v: _cfg(cell, v) for v in ("oc-sac", "sac")},
            "pairing_defects": [], "runs": runs,
            "baselines": {str(s): {"uniform": {"expected_failure_rate": [U[s]] * 2}, "oracle[replans every quarter]": {"expected_failure_rate": [R[s]] * 2}}
                          for s in (0.0, 0.2)}}  # fmt: skip


def _reports(vs, rates=None, default=lambda v, s, k: 0.36):
    """One report per configuration of the design; rates maps a configuration label to its rate function."""
    from check_dev_protocol import _cell_key, _cell_label

    reports = []
    for i, cell in enumerate(vs.load_design("2026-11-30")["cells"]):
        label = _cell_label(_cell_key(cell))
        reports.append(_report(cell, (rates or {}).get(label, default), f"train_val_{i}.json"))
    return reports


def _step2(vs, **changes):
    from check_dev_protocol import _cell_key, _cell_label

    checked = [{"name": f"train_dev_{i}.json", "length": LENGTH, "instance": [8, 5, 4, 2, 1], "configuration": _cell_label(_cell_key(cell))}
               for i, cell in enumerate(vs.load_design("2026-11-30")["cells"])]  # fmt: skip
    return {"failed": False, "widen_upward": False, "widen_downward": False, "lengths": [LENGTH], "reports": checked} | changes


def _select(vs, reports, step1=STEP1, step2=None, probe=PROBE, code=CODE):
    return vs.select(reports, step1, step2 or _step2(vs), probe, {}, code)


def _arm(result, name):
    return next(arm for arm in result["arms"] if arm["arm"] == name)


# --- the selection and its rows -----------------------------------------------------------------------------------------------


def test_each_agent_takes_its_own_lowest_c_given_mean_and_both_tables_hold_every_configuration(vs):
    rates = {"c-given fixed 0.1": lambda v, s, k: 0.33 if v == "oc-sac" else 0.37,
             "c-given learned c=0.89 critic-entropy 0": lambda v, s, k: 0.32 if v == "sac" else 0.38}  # fmt: skip
    lines, result = _select(vs, _reports(vs, rates))
    assert result["chosen"] == {"oc-sac": "c-given fixed 0.1", "sac": "c-given learned c=0.89 critic-entropy 0"}
    for variant in ("oc-sac", "sac"):  # the same 19 rows for both agents: 17 c-given candidates and the 2 no-c ones
        assert len(result["tables"][variant]) == 19
        assert sum(r["selectable"] for r in result["tables"][variant].values()) == 17
        assert all(r["selectable"] == label.startswith("c-given") for label, r in result["tables"][variant].items())
    assert result["matched_alpha"]["sac"] == pytest.approx(float(np.median([0.01 + 0.001 * k for k in range(10)])))
    assert result["matched_alpha"]["oc-sac"] == 0.1  # a fixed selection is matched at its own temperature
    assert result["selected_configuration"]["sac"] == {"temperature": "auto", "alpha": 0.0, "target_fraction": 0.89, "critic_entropy": 0.0}
    assert f"platform_fingerprint: {FP}" in lines and f"val_commit: {COMMIT}" in lines and "platform: hpc-a" in lines
    assert f"score_line_b_sha256: {'2' * 64}" in lines and f"val_selection_sha256: {'1' * 64}" in lines and f"train_agent_sha256: {'3' * 64}" in lines
    assert result["score_line_b_sha256"] == "2" * 64 and result["val_commit"] == COMMIT
    assert result["failed"] is False


def test_the_selection_bias_of_the_best_of_17_is_bootstrapped_over_the_val_seeds_beside_each_selection_and_changes_nothing(vs, monkeypatch):
    from check_dev_protocol import _cell_key, _cell_label

    def spread(i):  # a per-seed spread of its own for each candidate, around a level lowest at fixed 0.1 (the fourth)
        return lambda v, s, k: 0.33 + 0.0005 * abs(i - 3) + 0.01 * math.sin(3.0 * k + 0.7 * i)

    candidates = [_cell_label(_cell_key(cell)) for cell in vs.load_design("2026-11-30")["cells"] if cell["condition"] == "c-given"]
    rates = {label: spread(i) for i, label in enumerate(candidates)}
    lines, result = _select(vs, _reports(vs, rates))
    for variant in ("oc-sac", "sac"):
        values = np.array([[rates[label](variant, 0.0, seed) for seed in SEEDS] for label in candidates])
        index = np.random.default_rng(0).integers(10, size=(2000, 10))  # the seeds resampled with replacement, one draw for every candidate
        gaps = []
        for draw in index:
            means = values[:, draw].mean(axis=1)
            best = int(np.argmin(means))
            gaps.append(means[best] - values[best].mean())
        bias = result["selection_bias"][variant]
        assert bias["resamples"] == 2000 and bias["seed"] == 0 and bias["candidates"] == 17
        assert bias["mean"] == pytest.approx(np.mean(gaps), abs=1e-12)
        assert bias["ci95"] == pytest.approx(list(np.percentile(gaps, [2.5, 97.5])), abs=1e-12)
        assert bias["mean"] < 0  # the best of 17 in a resample sits below that candidate's own mean
        chosen = lines.index(next(line for line in lines if line.startswith(f"  chosen for {variant}:")))
        assert lines[chosen + 1] == (f"  selection bias for {variant}, descriptive, the selection unchanged: best of 17 candidates, the val seeds "
                                     f"resampled 2000 times at seed 0; mean of (the best-in-resample mean minus that candidate's full-sample mean) "
                                     f"{bias['mean']:+.4f}, 95% percentile interval [{bias['ci95'][0]:+.4f}, {bias['ci95'][1]:+.4f}]")  # fmt: skip
    assert result["chosen"] == {variant: min(candidates, key=lambda label: (result["tables"][variant][label]["mean"], candidates.index(label)))
                                for variant in ("oc-sac", "sac")}  # fmt: skip
    assert result["failed"] is False and "sizing" in result  # the selection runs through to the test launches
    monkeypatch.setattr(vs, "selection_bias", lambda values: {"resamples": 0, "seed": 0, "candidates": 17, "mean": 1.0, "ci95": [1.0, 1.0]})
    other_lines, other = _select(vs, _reports(vs, rates))
    assert {k: v for k, v in other.items() if k != "selection_bias"} == {k: v for k, v in result.items() if k != "selection_bias"}
    assert [line for line in other_lines if not line.startswith("  selection bias")] == [line for line in lines if not line.startswith("  selection bias")]


def test_the_selection_bias_imputes_a_diverged_run_as_the_row_does_and_breaks_a_tie_to_the_earlier_candidate(vs):
    assert vs.selection_bias(np.full((17, 10), 0.25)) == {"resamples": 2000, "seed": 0, "candidates": 17, "mean": 0.0, "ci95": [0.0, 0.0]}
    ties = np.full((3, 10), 0.25)
    ties[1, 0] = 0.0  # lowest in every resample that draws seed 100, else tied with the others
    biased = vs.selection_bias(ties)
    draws = np.random.default_rng(0).integers(10, size=(2000, 10))
    hit = (draws == 0).sum(axis=1)  # a tie goes to candidate 0, whose resampled mean is its full mean, so only these resamples count
    assert biased["mean"] == pytest.approx(np.mean(np.where(hit > 0, (0.25 * (10 - hit) / 10) - 0.225, 0.0)), abs=1e-12)

    def rate(variant, sigma, seed):
        return None if (variant, sigma, seed) == ("sac", 0.0, 100) else 0.30 + 0.002 * (seed - 100)

    lines, result = _select(vs, _reports(vs, {"c-given fixed 0.03": rate}))
    row = result["tables"]["sac"]["c-given fixed 0.03"]
    assert row["diverged"] == 1
    values = np.full((17, 10), 0.36)
    values[2] = [0.40] + [0.30 + 0.002 * k for k in range(1, 10)]  # fixed 0.03 is the design's third c-given candidate; U = 0.40 beats its own worst
    assert np.mean(values[2]) == pytest.approx(row["mean"])
    assert result["selection_bias"]["sac"] == vs.selection_bias(values)


def test_the_no_c_rows_are_descriptive_and_never_selectable_even_when_lowest(vs):
    rates = {"no-c learned c=0.89": lambda v, s, k: 0.20, "no-c learned c=0.89 critic-entropy 0": lambda v, s, k: 0.20}
    lines, result = _select(vs, _reports(vs, rates))
    assert result["chosen"] == {"oc-sac": "c-given fixed 0", "sac": "c-given fixed 0"}
    assert result["tables"]["sac"]["no-c learned c=0.89"]["mean"] == pytest.approx(0.20)
    assert not any("no-c" in line for line in lines if line.startswith("  chosen") or line.startswith("matched alpha") or line.startswith("test launch"))
    assert sum("never selectable and never run at test" in line for line in lines) == 2  # one heading per agent
    assert not any(label.startswith("no-c") for label in result["curve"])  # the curve holds the 17 candidates only


def test_an_exact_tie_goes_to_the_earlier_configuration_of_the_design_table(vs):
    lines, result = _select(vs, _reports(vs))
    assert result["chosen"] == {"oc-sac": "c-given fixed 0", "sac": "c-given fixed 0"}


def test_every_run_is_counted_and_a_diverged_run_takes_the_agents_own_worst(vs):
    def rate(variant, sigma, seed):
        if variant == "oc-sac" and sigma == 0.0 and seed == 100:
            return None
        return 0.30 + 0.001 * (seed - 100) if variant == "oc-sac" else 0.36

    lines, result = _select(vs, _reports(vs, {"c-given fixed 0.03": rate}))
    row = result["tables"]["oc-sac"]["c-given fixed 0.03"]
    values = {0.0: [0.40] + [0.30 + 0.001 * k for k in range(1, 10)], 0.2: [0.30 + 0.001 * k for k in range(10)]}  # U = 0.40 beats every own run
    assert row["runs"] == 10 and row["diverged"] == 1 and row["mean"] == pytest.approx(np.mean(values[0.0]))  # the selection reads noise 0
    assert row["learned"] == 9  # the diverged run has not learned; every other run captures more than half the replanner's gain
    assert row["iqm"] == pytest.approx(np.mean(sorted(values[0.0])[2:8]))
    half = 2.262157 * np.std(values[0.0], ddof=1) / np.sqrt(10)
    assert row["ci95"] == pytest.approx([np.mean(values[0.0]) - half, np.mean(values[0.0]) + half], abs=1e-6)
    noisy = row["by_noise"]["0.2"]  # descriptive, with its own interval
    half = 2.262157 * np.std(values[0.2], ddof=1) / np.sqrt(10)
    assert noisy["mean"] == pytest.approx(np.mean(values[0.2])) and noisy["ci95"] == pytest.approx([noisy["mean"] - half, noisy["mean"] + half], abs=1e-6)
    assert noisy["learned"] == 10 and noisy["diverged"] == 0 and row["by_noise"]["0.0"]["mean"] == row["mean"]
    assert result["tables"]["sac"]["c-given fixed 0.03"]["mean"] == pytest.approx(0.36)  # SAC's row is untouched by OC-SAC's run
    assert result["chosen"]["oc-sac"] == "c-given fixed 0.03"


def test_the_selection_reads_noise_0_only_and_noise_0_2_never_decides(vs):
    rates = {"c-given fixed 0.1": lambda v, s, k: 0.33 if s == 0.0 else 0.60,  # lowest at noise 0, far worst at noise 0.2
             "c-given fixed 0.3": lambda v, s, k: 0.35 if s == 0.0 else 0.10}  # fmt: skip
    lines, result = _select(vs, _reports(vs, rates))
    assert result["chosen"] == {"oc-sac": "c-given fixed 0.1", "sac": "c-given fixed 0.1"}
    assert any(line.startswith("oc-sac, c-given") and "selected on the noise-0 mean" in line for line in lines)
    (row,) = [line for line in lines if line.strip().startswith("c-given fixed 0.3 ")][:1]
    assert "noise 0: mean 0.3500" in row and "noise 0.2, descriptive: mean 0.1000" in row


def test_a_configuration_step_1_did_not_qualify_stays_a_candidate_of_both_agents_and_is_flagged_wherever_reported(vs):
    step1 = STEP1 | {"unqualified": ["c-given fixed 1"]}
    lines, result = _select(vs, _reports(vs, {"c-given fixed 1": lambda v, s, k: 0.30}), step1)
    for variant in ("oc-sac", "sac"):
        assert result["tables"][variant]["c-given fixed 1"]["qualified_at_step1"] is False
        assert result["chosen"][variant] == "c-given fixed 1"
    assert sum("[not qualified at step 1]" in line for line in lines) == 3  # both agents' rows and the curve's point
    assert _arm(result, "primary")["flags"] == [f"{v}'s selection c-given fixed 1 was not qualified at step 1" for v in ("oc-sac", "sac")]
    with pytest.raises(ValueError, match="does not hold"):
        _select(vs, _reports(vs), STEP1 | {"unqualified": ["c-given fixed 5"]})


def test_step_1_must_have_converged_for_the_design(vs):
    assert vs.step1_result("printout line\n" + json.dumps(STEP1) + "\n")["length"] == LENGTH
    for bad in (STEP1 | {"verdict": "STOP", "length": None}, STEP1 | {"design": "2026-11-26"}):
        with pytest.raises(ValueError, match="CONVERGED"):
            vs.step1_result(json.dumps(bad))


def test_step_1_under_the_amended_platform_rule_qualifies_the_same_cells(vs):
    """2026-11-30b differs from 2026-11-30 only in its platform rule, so its verdict qualifies L* for the same configurations."""
    assert vs.step1_result(json.dumps(STEP1 | {"design": "2026-11-30b"}))["length"] == LENGTH


# --- the floor ----------------------------------------------------------------------------------------------------------------


def _with_uniform_at_noise_0(reports, uniform):
    for report in reports:
        report["baselines"]["0.0"]["uniform"]["expected_failure_rate"] = [uniform] * 2
    return reports


def test_below_the_floor_line_b_is_not_tested_and_no_agent_row_is_printed(vs):
    lines, result = _select(vs, _with_uniform_at_noise_0(_reports(vs), 0.315))  # U - R = 0.015 < 2m
    assert result["not_tested"] is True and result["failed"] is True
    assert result["floor"]["uniform_minus_replanner"] == pytest.approx(0.015) and result["floor"]["passes"] is False
    assert not {"tables", "chosen", "curve", "arms", "sizing"} & set(result)
    assert lines[1].startswith("floor: at noise 0") and lines[1].endswith("NOT TESTED")
    assert any(line.startswith("line B is not tested") for line in lines)
    assert not any(line.startswith(("  c-given", "  chosen", "test launch", "matched")) for line in lines)
    lines, result = _select(vs, _with_uniform_at_noise_0(_reports(vs), 0.325))  # U - R = 0.025
    assert result["floor"]["passes"] and "tables" in result and lines[1].endswith("PASS")
    assert lines.index(lines[1]) < min(i for i, line in enumerate(lines) if line.startswith("  c-given"))  # the floor comes before any row


def test_a_replanner_failing_no_less_than_uniform_is_not_tested_at_noise_0_and_printed_at_noise_0_2(vs):
    lines, result = _select(vs, _with_uniform_at_noise_0(_reports(vs), 0.29))  # R = 0.30 above U
    assert result["not_tested"] and result["failed"] and "tables" not in result
    assert any(line.startswith("line B is not tested: the replanner does not fail less than uniform mixing at noise 0") for line in lines)
    reports = _reports(vs, {"c-given fixed 0.1": lambda v, s, k: 0.33 if v == "oc-sac" else 0.37, "c-given fixed 0.3": lambda v, s, k: 0.32 if v == "sac" else 0.38})
    for report in reports:
        report["baselines"]["0.2"]["uniform"]["expected_failure_rate"] = [0.34] * 2  # below the replanner's 0.35
    lines, result = _select(vs, reports)
    assert not result["failed"] and result["replanner_fails_less"] == {"0.0": True, "0.2": False}
    assert result["tables"]["oc-sac"]["c-given fixed 0.1"]["by_noise"]["0.2"]["learned"] is None
    assert any(line.startswith("at noise 0.2 the every-quarter replanner does not fail less than uniform mixing") for line in lines)
    rows = [line for line in lines if line.startswith("  c-given fixed") and "learned" in line]  # the table's rows, not the curve's
    assert len(rows) == 2 * 13 and all("noise 0.2, descriptive" in line and "learned not computed" in line for line in rows)


def test_the_resolution_of_step_1_is_printed_from_baselines_and_marks_the_rider_above_1(vs):
    lines, result = _differing(vs)
    grain = result["resolution"]
    assert grain["delta"] == 0.05 and grain["failure_rate"] == pytest.approx(0.005) and grain["in_units_of_m"] == pytest.approx(0.5)
    assert grain["coarser_than_m"] is False
    (line,) = [line for line in lines if line.startswith("resolution (baselines only)")]
    assert line.endswith("<= 1") and lines.index(line) == 2  # right after the floor, before any agent row
    reports = _with_uniform_at_noise_0(_reports(vs, {"c-given fixed 0.1": lambda v, s, k: 0.33}), 0.60)  # U - R = 0.30
    lines, result = _select(vs, reports)
    assert result["resolution"]["coarser_than_m"] and result["resolution"]["in_units_of_m"] == pytest.approx(1.5)
    (line,) = [line for line in lines if line.startswith("resolution (baselines only)")]
    assert line.endswith(f'carries the rider "{vs.RIDER}"')
    assert vs.RIDER == "at L*, whose convergence is resolved to 0.05 of the replanner's gain, coarser than m"


# --- the matched curve ----------------------------------------------------------------------------------------------------------


def test_the_curve_is_the_paired_difference_per_candidate_with_the_pooled_worst_for_a_diverged_run(vs):
    def rate(variant, sigma, seed):
        if variant == "oc-sac" and sigma == 0.0 and seed == 100:
            return None
        if variant == "sac" and sigma == 0.0 and seed == 105:
            return 0.45  # above uniform: the pooled worst comes from SAC's run
        return 0.33 + 0.001 * (seed - 100) if variant == "oc-sac" else 0.35

    lines, result = _select(vs, _reports(vs, {"c-given fixed 0.1": rate}))
    assert len(result["curve"]) == 17
    oc = [0.45] + [0.33 + 0.001 * k for k in range(1, 10)]
    sac = [0.35] * 5 + [0.45] + [0.35] * 4
    d = np.subtract(oc, sac)
    point = result["curve"]["c-given fixed 0.1"]["0.0"]
    half = 2.262157 * np.std(d, ddof=1) / np.sqrt(10)
    assert point["mean"] == pytest.approx(np.mean(d)) and point["ci95"] == pytest.approx([np.mean(d) - half, np.mean(d) + half], abs=1e-6)
    assert point["iqm"] == pytest.approx(np.mean(np.sort(d)[2:8]))
    assert result["tables"]["oc-sac"]["c-given fixed 0.1"]["by_noise"]["0.0"]["mean"] == pytest.approx(np.mean([0.40, *oc[1:]]))  # own worst in its own row
    assert result["curve"]["c-given fixed 0.1"]["0.2"]["mean"] == pytest.approx(np.mean([0.33 + 0.001 * k - 0.35 for k in range(10)]))
    headings = [line for line in lines if line.startswith("matched-temperature curve")]
    assert len(headings) == 2 and all("(selection seeds, descriptive)" in line for line in headings)
    coupled, decoupled = (lines[lines.index(h) + 1 : lines.index(h) + 10] for h in headings)
    assert all("critic-entropy" not in line for line in coupled) and len(coupled) == len(decoupled) == 9
    assert coupled[0].split("noise")[0].strip() == decoupled[0].split("noise")[0].strip() == "c-given fixed 0"  # fixed 0 stands in both
    assert all("critic-entropy 0" in line for line in decoupled[1:])


# --- the matched arms, the sizing and the test launches -------------------------------------------------------------------------


def _differing(vs):
    rates = {"c-given fixed 0.1": lambda v, s, k: 0.33 + 0.002 * (k - 100) if v == "oc-sac" else 0.37,
             "c-given learned c=0.89 critic-entropy 0": lambda v, s, k: 0.32 + 0.001 * ((k * 7) % 10) if v == "sac" else 0.38}  # fmt: skip
    return _select(vs, _reports(vs, rates))


def test_each_selection_gives_a_matched_arm_at_its_whole_configuration_on_its_own_seed_block(vs):
    lines, result = _differing(vs)
    n = result["sizing"]["n"]
    primary, oc_arm, sac_arm = (_arm(result, name) for name in ("primary", "matched-oc-sac", "matched-sac"))
    assert primary["seeds"] == list(range(1000, 1000 + n))
    assert oc_arm["seeds"] == list(range(1000 + n, 1000 + 2 * n)) and sac_arm["seeds"] == list(range(1000 + 2 * n, 1000 + 3 * n))
    assert primary["settings"] == ["--set-oc-sac", "temperature=fixed", "alpha=0.1", "--set-sac", "temperature=auto", "target_fraction=0.89", "critic_entropy=0"]
    assert oc_arm["settings"] == ["--set", "temperature=fixed", "alpha=0.1"]
    alpha = result["matched_alpha"]["sac"]
    assert sac_arm["settings"][:3] == ["--set", "temperature=fixed", f"alpha={alpha!r}"] and sac_arm["settings"][3:] == ["critic_entropy=0"]
    assert float(sac_arm["settings"][2].partition("=")[2]) == alpha  # printed exactly
    assert all(arm["launched"] for arm in (primary, oc_arm, sac_arm))
    assert sac_arm["configuration"] == {v: {"temperature": "fixed", "alpha": alpha, "target_fraction": 0.89, "critic_entropy": 0.0} for v in ("oc-sac", "sac")}
    assert primary["configuration"] == result["selected_configuration"]
    assert result["constructions_differ"] and primary["flags"][0] == "the two selections differ in critic construction"
    assert any(line.startswith("the two selections differ in critic construction") and line.endswith("the tuned verdict says so") for line in lines)
    arguments = primary["arguments"]
    assert arguments[:6] == ["--tier", "test", "--condition", "c-given", "--class-sizes", "8"]
    assert arguments[arguments.index("--sigmas") + 1 : arguments.index("--sigmas") + 3] == ["0.0", "0.2"]
    assert arguments[arguments.index("--quarters") + 1] == str(LENGTH) and arguments[arguments.index("--episodes") + 1] == "10"
    assert [int(s) for s in arguments[arguments.index("--seeds") + 1 :]] == primary["seeds"]
    assert sum(line.startswith("  experiments/train_agent.py --tier test") for line in lines) == 3


def test_the_launch_settings_train_each_agent_exactly_as_its_val_configuration_did(vs):
    """Every candidate's per-agent settings parse, through train_agent.py, to the configuration the val launcher's --set gives it."""
    from check_dev_protocol import _cell_key

    sys.path.insert(0, str(EXPERIMENTS))
    try:
        import train_agent
    finally:
        sys.path.remove(str(EXPERIMENTS))
    from ocmdp.agents.oc_sac import SACConfig

    launcher = (ROOT / "tools/launch_val_selection.sh").read_text(encoding="utf-8")
    snippet = re.search(r"cells\(\) \{.*?<<'EOF'\n(.*?)\nEOF", launcher, re.S).group(1)
    printed = subprocess.run([sys.executable, "-c", snippet, "2026-11-30"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    parser = argparse.ArgumentParser()
    for cell, line in zip(vs.load_design("2026-11-30")["cells"], printed, strict=True):
        key = _cell_key(cell)
        val = SACConfig(total_quarters=LENGTH, **train_agent._parse_overrides(parser, line.split("|")[2].split(), LENGTH))
        own = train_agent.variant_overrides(parser, {}, {v: vs.pairs(vs.cell_overrides(key)) for v in ("oc-sac", "sac")}, LENGTH)
        for variant in ("oc-sac", "sac"):
            assert SACConfig(total_quarters=LENGTH, **own[variant]) == val
        assert vs.configuration(vs.cell_overrides(key)) == {k: getattr(val, k) for k in train_agent.PER_AGENT_FIELDS}
    lines, result = _differing(vs)
    for arm in result["arms"]:
        flags = {"--set": [], "--set-oc-sac": [], "--set-sac": []}
        current = None
        for token in arm["settings"]:
            current, _ = (token, None) if token in flags else (current, flags[current].append(token))
        shared = train_agent._parse_overrides(parser, flags["--set"], LENGTH)
        merged = train_agent.variant_overrides(parser, shared, {"oc-sac": flags["--set-oc-sac"], "sac": flags["--set-sac"]}, LENGTH)
        for variant in ("oc-sac", "sac"):
            config = SACConfig(total_quarters=LENGTH, **merged[variant])
            assert {k: getattr(config, k) for k in train_agent.PER_AGENT_FIELDS} == arm["configuration"][variant]


def test_the_launcher_refuses_val_unless_step_1_converged_at_l_star_and_step_2_passed_on_the_19_configurations_there(vs, tmp_path):
    launcher = (ROOT / "tools/launch_val_selection.sh").read_text(encoding="utf-8")
    snippet = re.search(r"require_verdicts\(\) \{.*?<<'EOF' \|\| exit 2\n(.*?)\nEOF", launcher, re.S).group(1)
    step1, step2 = tmp_path / "step1.txt", tmp_path / "step2.txt"
    step1.write_text("checker lines\n" + json.dumps(STEP1) + "\n", encoding="utf-8")
    environment = {"PYTHONPATH": f"{ROOT}:{EXPERIMENTS}", "PATH": "/usr/bin:/bin"}

    def run(result, length=LENGTH):
        step2.write_text("checker lines\n" + json.dumps(result) + "\n", encoding="utf-8")
        return subprocess.run([sys.executable, "-c", snippet, str(step1), str(step2), str(length)], cwd=ROOT, env=environment, capture_output=True, text=True)

    passed = _step2(vs)
    assert run(passed).returncode == 0
    for result, length, match in ((passed, 12_000, "not 12000"), (passed | {"reports": passed["reports"][1:]}, LENGTH, "19 configurations"),
                                  (passed | {"widen_downward": True}, LENGTH, "downward"), (passed | {"failed": True}, LENGTH, "did not pass")):  # fmt: skip
        done = run(result, length)
        assert done.returncode == 1 and done.stderr.startswith("refused: ") and match in done.stderr



def _launcher_value(name: str) -> str:
    launcher = (ROOT / "tools/launch_val_selection.sh").read_text(encoding="utf-8")
    return re.search(rf"^{name}=(\S+)", launcher, re.M).group(1)


def test_the_launcher_and_the_runbook_run_one_code_rule_with_step_1s_commit():
    launcher = (ROOT / "tools/launch_val_selection.sh").read_text(encoding="utf-8")
    assert _launcher_value("CODE_RULE") == "tools/val_code_rule.py" and not re.search(r"^(CHANGEABLE|LIBRARY)=", launcher, re.M)
    function = re.search(r"^require_locked_clean\(\) \{.*?^\}", launcher, re.M | re.S).group(0)
    assert '"$PY" "$CODE_RULE" "$STEP1_COMMIT" HEAD || exit 2' in function
    runbook = (ROOT / "tools/after_step1_decision.sh").read_text(encoding="utf-8")
    value = re.search(r"^launcher_value\(\) \{.*\}", runbook, re.M).group(0)
    for name in ("STEP1_COMMIT", "CODE_RULE"):
        done = subprocess.run(["bash", "-c", f'LAUNCHER=tools/launch_val_selection.sh; {value}\nlauncher_value {name}'], cwd=ROOT,
                              capture_output=True, text=True, check=True)  # fmt: skip
        assert done.stdout.strip() == _launcher_value(name)
    ready = re.search(r"^require_val_ready\(\) \{.*?^\}", runbook, re.M | re.S).group(0)
    assert "rule=$(launcher_value CODE_RULE)" in ready and '"$PY" "$rule" "$STEP1_COMMIT" HEAD >&2 || exit 2' in ready


STEP1_TREE = {  # a scratch repository's step-1 commit: train_agent.py's imports, and files no val job imports
    "experiments/train_agent.py": "import json\n\nimport stats\nfrom ocmdp import agents\n\n\ndef remote():\n    import modal_backend\n",
    "experiments/stats.py": "from intervals import t_interval\n",
    "experiments/intervals/__init__.py": "from .student import t_interval\n",
    "experiments/intervals/student.py": "import math\n",
    "experiments/modal_backend.py": "import modal\n",
    "experiments/check_dev_protocol.py": "from stats import t_interval\nfrom train_agent import remote\n",
    "experiments/val_selection.py": "import check_dev_protocol\n",
    "experiments/score_line_b.py": "import json\n",
    "experiments/step1_designs.json": "{}\n",
    "experiments/claim_a_power.py": "import stats\n",
    "experiments/claim_a_candidate_settings_2026-11-29.json": "[]\n",
    "ocmdp/__init__.py": "",
    "ocmdp/agents.py": "import numpy\n",
    "pyproject.toml": "[project]\n",
    "seeds.yaml": "dev: [0, 39]\n",
}
LIBRARY_CHANGED = "refused: the training library (ocmdp pyproject.toml seeds.yaml) differs from step 1's commit"


def _imported(path: str, chain: str) -> str:
    return f"refused: {path} differs from step 1's commit {{step1}}, and a val job imports it ({chain}); "


@pytest.mark.parametrize("changes, refusal, refused", [
    ({"experiments/claim_a_power.py": None, "experiments/claim_a_candidate_settings_2026-11-29.json": None,
      "experiments/sweep_phase_offset.py": "import stats\n"}, None, 0),
    ({"experiments/check_dev_protocol.py": None, "experiments/step1_designs.json": None, "experiments/val_selection.py": None,
      "experiments/score_line_b.py": None}, None, 0),
    ({"experiments/train_agent.py": None}, None, 0),
    ({"experiments/train_agent.py": "import stats\nfrom ocmdp import agents\n", "experiments/modal_backend.py": None}, None, 0),
    ({"experiments/stats.py": None}, _imported("experiments/stats.py", "experiments/train_agent.py -> experiments/stats.py"), 1),
    ({"experiments/intervals/student.py": None}, _imported("experiments/intervals/student.py", "experiments/train_agent.py -> experiments/stats.py -> "
                                                           "experiments/intervals/__init__.py -> experiments/intervals/student.py"), 1),
    ({"experiments/modal_backend.py": None}, _imported("experiments/modal_backend.py", "experiments/train_agent.py -> experiments/modal_backend.py"), 1),
    ({"experiments/train_agent.py": STEP1_TREE["experiments/train_agent.py"] + "import schedule\n", "experiments/schedule.py": "import math\n"},
     _imported("experiments/schedule.py", "experiments/train_agent.py -> experiments/schedule.py"), 1),
    ({"ocmdp/agents.py": None}, LIBRARY_CHANGED, 2),
    ({"seeds.yaml": None}, LIBRARY_CHANGED, 1),
    ({"pyproject.toml": None}, LIBRARY_CHANGED, 1),
], ids=["claim-a-analysis", "checks-and-line-b-scripts", "train-agent-itself", "an-import-train-agent-dropped", "direct-import",
        "transitive-import-through-a-package", "import-inside-a-function", "a-new-module-train-agent-imports", "library-module", "seeds",
        "pyproject"])  # fmt: skip
def test_the_launcher_refuses_a_change_since_step_1_to_what_a_val_job_imports_and_to_nothing_else(tmp_path, changes, refusal, refused):
    """The launcher's require_locked_clean and its CODE_RULE, run on a scratch repository whose first commit stands for step 1's."""
    launcher = (ROOT / "tools/launch_val_selection.sh").read_text(encoding="utf-8")
    function = re.search(r"^require_locked_clean\(\) \{.*?^\}", launcher, re.M | re.S).group(0)
    rule = _launcher_value("CODE_RULE")
    repo = tmp_path / "clone"
    environment = {"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1",
                   "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.invalid", "GIT_COMMITTER_NAME": "test",
                   "GIT_COMMITTER_EMAIL": "test@example.invalid"}  # fmt: skip

    def git(*args) -> str:
        return subprocess.run(["git", *args], cwd=repo, env=environment, capture_output=True, text=True, check=True).stdout.strip()

    def write(name: str, text: str) -> None:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")

    repo.mkdir()
    git("init", "-q")
    for name, text in {**STEP1_TREE, rule: (ROOT / rule).read_text(encoding="utf-8")}.items():
        write(name, text)
    git("add", "-A")
    git("commit", "-q", "-m", "step 1")
    step1 = git("rev-parse", "HEAD")
    write("runs/train/launches/step1_2026_11_30/head", step1 + "\n")
    for name, text in changes.items():
        write(name, text if text is not None else STEP1_TREE[name] + ("VAL = True\n" if name.endswith(".py") else "\n"))
    git("add", "-A")
    git("commit", "-q", "-m", "val")
    script = "\n".join([f"PY={sys.executable} OCMDP_LOCK={git('rev-parse', 'HEAD')} STEP1_COMMIT={step1} CODE_RULE={rule}",
                        "STEP1_HEAD=runs/train/launches/step1_2026_11_30/head", function, "require_locked_clean && echo allowed"])  # fmt: skip
    done = subprocess.run(["bash", "-c", script], cwd=repo, env=environment, capture_output=True, text=True)
    if refusal is None:
        assert done.returncode == 0 and done.stdout.splitlines()[-1] == "allowed" and done.stdout.startswith("code rule: "), done.stderr
    else:
        assert done.returncode == 2 and done.stderr.startswith(refusal.format(step1=step1)), done.stderr
        assert done.stderr.count("refused: ") == refused, done.stderr


def test_the_runbook_gate_needs_step_2_under_step_1s_design_and_a_checker_whose_step_2_takes_one(vs, tmp_path):
    runbook = (ROOT / "tools/after_step1_decision.sh").read_text(encoding="utf-8")
    gate = re.search(r"val_gate\(\) \{.*?<<'EOF'\n(.*?)\nEOF", runbook, re.S).group(1)
    design = re.search(r"require_design\(\) \{.*?<<'EOF' \|\| exit 2\n(.*?)\nEOF", runbook, re.S).group(1)
    environment = {"PYTHONPATH": f"{ROOT}:{EXPERIMENTS}", "PATH": "/usr/bin:/bin"}
    step1, step2 = tmp_path / "step1.txt", tmp_path / "step2.txt"
    step1.write_text("checker lines\n" + json.dumps(STEP1 | {"design": "2026-11-30b"}) + "\n", encoding="utf-8")

    def run(snippet, *arguments):
        return subprocess.run([sys.executable, "-c", snippet, *arguments], cwd=ROOT, env=environment, capture_output=True, text=True)

    for checked, refused in (("2026-11-30b", False), (None, True), ("2026-11-30", True)):
        step2.write_text("checker lines\n" + json.dumps(_step2(vs, design=checked)) + "\n", encoding="utf-8")
        done = run(gate, str(step1), str(step2))
        if refused:
            assert done.returncode == 1 and f"step 2 ran under design {checked!r}, not step 1's '2026-11-30b'" in done.stderr, done.stderr
        else:
            assert done.returncode == 0 and done.stdout.strip() == f"{LENGTH}|2026-11-30b|19", done.stderr
    done = run(design, "2026-11-30", "2026-11-30b")
    assert done.returncode == 0, done.stderr  # this checkout's table and checker, step 2's design included

def test_a_matched_arm_at_alpha_0_is_not_launched_and_one_configuration_runs_no_companion(vs):
    rates = {"c-given fixed 0": lambda v, s, k: 0.33 if v == "oc-sac" else 0.37, "c-given fixed 0.1": lambda v, s, k: 0.32 if v == "sac" else 0.38}
    lines, result = _select(vs, _reports(vs, rates))
    assert result["chosen"] == {"oc-sac": "c-given fixed 0", "sac": "c-given fixed 0.1"}
    oc_arm, sac_arm = _arm(result, "matched-oc-sac"), _arm(result, "matched-sac")
    assert not oc_arm["launched"] and "matched alpha is 0" in oc_arm["reason"] and "other arm alone" in oc_arm["reason"]
    assert sac_arm["launched"] and sac_arm["settings"] == ["--set", "temperature=fixed", "alpha=0.1"]
    assert any(line.startswith("test launch matched-oc-sac") and "not launched" in line for line in lines)
    rates = {"c-given fixed 0.3": lambda v, s, k: 0.33}
    lines, result = _select(vs, _reports(vs, rates))  # both agents at fixed 0.3
    assert [arm["launched"] for arm in result["arms"]] == [True, False, False]
    assert all("same configuration" in arm["reason"] for arm in result["arms"][1:])


def test_a_learned_selection_with_no_completed_run_stops_for_the_owner(vs):
    lines, result = _select(vs, _reports(vs, {"c-given learned c=0.77": lambda v, s, k: None if v == "sac" else 0.46}, default=lambda v, s, k: 0.46))
    assert result["chosen"]["sac"] == "c-given learned c=0.77" and result["matched_alpha"]["sac"] is None
    assert result["failed"] and "arms" not in result and any(line.startswith("STOP for the owner") for line in lines)


# --- the bias bound -----------------------------------------------------------------------------------------------------------


def test_the_bias_bound_is_alpha_times_the_entropy_range_over_the_reward_scale_for_each_selection(vs):
    lines, result = _differing(vs)  # OC-SAC at fixed 0.1 coupled, SAC at learned c = 0.89 decoupled
    bound = result["bias_bound"]
    alpha = result["matched_alpha"]["sac"]
    assert bound["agents"]["oc-sac"]["bound"] == pytest.approx(0.1 * math.log(5) / 10.0)
    assert bound["agents"]["sac"]["bound"] == pytest.approx(alpha * math.log(20) / 10.0)  # the decoupled selection under the same rule
    assert bound["agents"]["oc-sac"]["realised_share"] == pytest.approx(0.1 * (1.0 - 0.0) / 10.0)  # own entropy: action minus within-class
    assert bound["agents"]["sac"]["realised_share"] == pytest.approx(alpha * (2.0 - 0.0) / 10.0)
    assert bound["max"] == pytest.approx(0.1 * math.log(5) / 10.0) and bound["passes"] and bound["effectively_none"] == ["sac"]
    assert any(line.startswith("  max_i B_i") and line.endswith("PASS") for line in lines)
    assert _arm(result, "primary")["flags"][-1] == "entropy against effectively none (B_i below m for sac)"
    assert any("entropy against effectively none" in line and line.startswith("  min_i B_i < m <= max_i B_i") for line in lines)


def test_below_the_bias_bound_the_test_arms_are_not_tested_and_no_launch_is_proposed(vs):
    for rates in ({}, {"c-given fixed 0.03 critic-entropy 0": lambda v, s, k: 0.30}):  # both at fixed 0; both at decoupled 0.03, B = 0.03 log 20 / 10 < m
        lines, result = _select(vs, _reports(vs, rates))
        assert result["not_tested"] and result["failed"] and result["bias_bound"]["passes"] is False
        assert not {"arms", "sizing"} & set(result)
        assert [line for line in lines if line.startswith("test launch")] == [f"test launch {arm}: not tested (max_i B_i < m)" for arm in vs.ARMS]
        assert not any(line.startswith("  experiments/train_agent.py") for line in lines)
    assert result["bias_bound"]["agents"]["sac"]["bound"] == pytest.approx(0.03 * math.log(20) / 10.0)


def test_the_bias_bound_reads_one_entropy_range_per_agent_and_refuses_records_that_disagree(vs):
    reports = _reports(vs)
    reports[5]["runs"][7]["entropy_range"]["maximum"] = 2.9  # one SAC run off the others
    with pytest.raises(ValueError, match="different reachable entropy ranges"):
        _select(vs, reports)


def test_the_sizing_follows_the_rule_from_the_two_selected_rows_at_noise_0(vs):
    from stats import t_quantile

    assert vs.chi2_quantile(0.20, 9) == pytest.approx(CHI2_020_9, abs=1e-5)
    assert math.sqrt(9 / vs.chi2_quantile(0.20, 9)) == pytest.approx(1.293, abs=5e-4)
    assert vs.t_cdf(2.262157, 9) == pytest.approx(0.975, abs=1e-6) and vs.t_cdf(-1.383029, 9) == pytest.approx(0.10, abs=1e-6)
    oc = [0.30, 0.31, 0.33, 0.29, 0.30, 0.32, 0.31, 0.28, 0.30, 0.33]
    sac = [0.31, 0.30, 0.32, 0.31, 0.29, 0.33, 0.30, 0.30, 0.31, 0.32]
    size = vs.sizing(oc, sac)
    s_oc, s_sac, s_d = np.std(oc, ddof=1), np.std(sac, ddof=1), np.std(np.subtract(oc, sac), ddof=1)
    sigma = math.sqrt(9 / CHI2_020_9) * max(s_d, math.hypot(s_oc, s_sac))
    assert size["sigma_d"] == pytest.approx(sigma, rel=1e-6)
    n = next(n for n in range(10, 1_000) if n >= ((t_quantile(0.95, n - 1) + t_quantile(0.90, n - 1)) * sigma / 0.01) ** 2)
    assert size["n"] == n and not size["capped"] and size["planned_power"] >= 0.8
    assert vs.tost_power(n - 1, sigma) < 0.8 <= vs.tost_power(n, sigma)  # the rule and the power agree at the boundary
    wide = vs.sizing([0.2, 0.4] * 5, [0.4, 0.2] * 5)
    assert wide["capped"] and wide["n"] == wide["cap"] == 63 and 2 * wide["n"] + 2 <= 128
    assert wide["planned_power"] == pytest.approx(max(0.0, 2 * vs.t_cdf(0.01 * math.sqrt(63) / wide["sigma_d"] - t_quantile(0.95, 62), 62) - 1))
    assert vs.sizing([0.3] * 10, [0.3] * 10)["n"] == 10  # no spread: the minimum of 10 seeds


def test_the_selection_sizes_from_the_noise_0_values_of_the_selected_rows_with_the_pooled_worst(vs):
    rates = {"c-given fixed 0.1": lambda v, s, k: (None if (s, k) == (0.0, 103) else 0.30 + 0.004 * ((k * 3) % 10)) if v == "oc-sac" else 0.37,
             "c-given fixed 0.3": lambda v, s, k: 0.31 + 0.003 * ((k * 7) % 10) if v == "sac" else 0.38}  # fmt: skip
    lines, result = _select(vs, _reports(vs, rates))
    assert result["chosen"] == {"oc-sac": "c-given fixed 0.1", "sac": "c-given fixed 0.3"}
    oc = [0.30 + 0.004 * ((k * 3) % 10) for k in SEEDS]
    sac = [0.31 + 0.003 * ((k * 7) % 10) for k in SEEDS]
    oc[3] = max(0.40, *oc[:3], *oc[4:], *sac)  # OC-SAC's diverged seed 103 at the pooled worst, here uniform
    assert result["sizing"] == vs.sizing(oc, sac)
    assert any(line.startswith("sizing (noise 0, the two selected rows, pooled-worst imputation)") for line in lines)


# --- refusals and the command line ----------------------------------------------------------------------------------------------


def _refused(vs, edit, match):
    reports = _reports(vs)
    edit(reports)
    with pytest.raises(ValueError, match=match):
        _select(vs, reports)


def test_parity_and_protocol_breaches_are_refused_before_any_value_is_computed(vs):
    def other_fingerprint(r):
        r[3]["runs"][5]["host"]["fingerprint"]["platform_fingerprint"] = r[3]["runs"][4]["host"]["fingerprint"]["platform_fingerprint"] = "b" * 64

    def agents_differ(r):
        r[2]["sac_config"]["sac"]["alpha"] = 0.1

    def shared_setting(r):
        for variant in ("oc-sac", "sac"):
            r[4]["sac_config"][variant]["learning_starts"] = 2_000

    def baselines(r):
        r[6]["baselines"]["0.2"]["uniform"]["expected_failure_rate"] = [0.46, 0.46]

    _refused(vs, lambda r: r.pop(), "no report for")
    _refused(vs, lambda r: r.append(json.loads(json.dumps(r[0]))), "two reports")
    _refused(vs, other_fingerprint, "platform fingerprints, not one")
    _refused(vs, agents_differ, "beyond their entropy space")
    _refused(vs, shared_setting, "shared agent settings")
    _refused(vs, baselines, "baselines uniform at noise 0.2 differ")
    _refused(vs, lambda r: r[1]["args"].update(tier="dev"), "not val")
    _refused(vs, lambda r: r[1]["args"].update(seeds=SEEDS[:9]), "val seeds")
    _refused(vs, lambda r: r[1]["args"].update(sigmas=[0.0]), "noise")
    _refused(vs, lambda r: r[1]["git"].update(dirty=True), "uncommitted")
    _refused(vs, lambda r: r[1]["git"].update(commit="d" * 40), "commit or code state")
    _refused(vs, lambda r: r[1].update(evaluation_episode_seeds=[7, 9]), "evaluation episodes")
    _refused(vs, lambda r: [c.update(total_quarters=48_000) for c in r[1]["sac_config"].values()], "L\\* of 24000")
    _refused(vs, lambda r: [run.update(seed=150) for run in r[1]["runs"][:2]], "one run per agent")  # a whole pair on a seed outside the set
    _refused(vs, lambda r: r[1]["runs"].pop(), "pairing defects")  # SAC's run of the last pair is missing
    _refused(vs, lambda r: r[1]["runs"][0]["host"].update(pid=1), "pairing defects")
    _refused(vs, lambda r: [run["host"]["fingerprint"]["arithmetic_canary"].update(size="tiny") for run in r[1]["runs"][:2]], "reduced arithmetic canary")


def test_the_selection_runs_only_from_the_reports_clean_commit(vs):
    for code, match in ((CODE | {"dirty": True}, "uncommitted code"), (CODE | {"commit": "d" * 40}, "same training code"),
                        (CODE | {"train_agent_sha256": None}, "no blob")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            _select(vs, _reports(vs), code=code)


def test_step_2_must_have_passed_without_widening_on_all_19_configurations_at_l_star(vs):
    passed = _step2(vs)
    for changes, match in (({"failed": True}, "did not pass"), ({"widen_upward": True}, "upward"), ({"widen_downward": True}, "downward"),
                           ({"reports": None}, "lists no reports"), ({"reports": passed["reports"][:-1]}, "19 configurations"),
                           ({"reports": passed["reports"] + passed["reports"][:1]}, "19 configurations"),
                           ({"reports": [r | {"length": 12_000} if i == 3 else r for i, r in enumerate(passed["reports"])]}, "off L\\* = 24000"),
                           ({"reports": [r | {"instance": [2, 2]} if i == 3 else r for i, r in enumerate(passed["reports"])]}, "off class sizes")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            _select(vs, _reports(vs), step2=_step2(vs, **changes))
    lines, result = _select(vs, _reports(vs))
    assert result["step2_reports"] == [r["name"] for r in passed["reports"]]
    assert any(line.startswith("step 2: passed without widening, on the 19 configurations at L* = 24000") for line in lines)


def test_the_val_fingerprint_must_be_the_step_1_probes(vs):
    other = PROBE | {"runs": [{"host": {"fingerprint": {"platform_fingerprint": "b" * 64}}}]}
    with pytest.raises(ValueError, match="not val's"):
        _select(vs, _reports(vs), probe=other)
    with pytest.raises(ValueError, match="not val's"):
        _select(vs, _reports(vs), probe=PROBE | {"runs": PROBE["runs"] + other["runs"]})


def test_a_second_printout_for_one_l_star_is_never_written(vs, tmp_path):
    assert vs.printout_path(tmp_path, LENGTH) == tmp_path / "selection_24000.txt"
    (tmp_path / "selection_12000.txt").write_text("other length\n", encoding="utf-8")
    assert vs.printout_path(tmp_path, LENGTH) == tmp_path / "selection_24000.txt"
    for name in ("selection_24000.txt", "selection_24000_20261129_101010.txt"):
        folder = tmp_path / name.removesuffix(".txt")
        folder.mkdir()
        (folder / name).write_text("earlier\n", encoding="utf-8")
        with pytest.raises(ValueError, match="exists"):
            vs.printout_path(folder, LENGTH)


def _write(vs, tmp_path, reports):
    paths = []
    for report in reports:
        path = tmp_path / report.pop("_path")
        path.write_text(json.dumps(report), encoding="utf-8")
        paths.append(str(path))
    files = {}
    for name, value in (("step1.txt", STEP1), ("step2.txt", _step2(vs))):
        files[name] = tmp_path / name
        files[name].write_text("checker lines\n" + json.dumps(value) + "\n", encoding="utf-8")
    probe = tmp_path / PROBE["_path"]
    probe.write_text(json.dumps({k: v for k, v in PROBE.items() if k != "_path"}), encoding="utf-8")
    return ["--step1", str(files["step1.txt"]), "--step2", str(files["step2.txt"]), "--probe", str(probe), "--out", str(tmp_path / "out"), *paths]


def _cli(vs, tmp_path, reports, monkeypatch):
    arguments = _write(vs, tmp_path, reports)
    monkeypatch.setattr(vs, "code_state", lambda commit: CODE | {"commit": commit})
    monkeypatch.setattr(sys, "argv", ["val_selection.py", *arguments])
    return arguments


def test_the_command_line_prints_and_writes_the_printout_once_and_never_a_second(vs, tmp_path, monkeypatch, capsys):
    rates = {"c-given fixed 0.1": lambda v, s, k: 0.33 if v == "oc-sac" else 0.37, "c-given fixed 0.3": lambda v, s, k: 0.32 if v == "sac" else 0.38}
    _cli(vs, tmp_path, _reports(vs, rates), monkeypatch)
    assert vs.main() == 0
    printed = capsys.readouterr()
    written = (tmp_path / "out" / "selection_24000.txt").read_text(encoding="utf-8")
    assert printed.out == written and "printout written to" in printed.err
    lines = written.splitlines()
    assert f"platform_fingerprint: {FP}" in lines and json.loads(lines[-1])["chosen"]["sac"] == "c-given fixed 0.3"
    assert f"score_line_b_sha256: {'2' * 64}" in lines
    assert sum(line.startswith("input ") for line in lines) == 22  # the two checker printouts, the probe and the 19 reports, each with its SHA-256
    with pytest.raises(SystemExit) as stop:
        vs.main()
    assert stop.value.code == 1 and "a second is never written" in capsys.readouterr().err
    assert (tmp_path / "out" / "selection_24000.txt").read_text(encoding="utf-8") == written


def test_the_command_line_writes_a_not_tested_result_and_exits_1_and_writes_nothing_for_a_refused_input_set(vs, tmp_path, monkeypatch, capsys):
    arguments = _cli(vs, tmp_path, _with_uniform_at_noise_0(_reports(vs), 0.31), monkeypatch)
    assert vs.main() == 1
    lines = (tmp_path / "out" / "selection_24000.txt").read_text(encoding="utf-8").splitlines()
    assert lines[1].endswith("NOT TESTED") and json.loads(lines[-1])["not_tested"] is True
    monkeypatch.setattr(sys, "argv", ["val_selection.py", *arguments[:-1], "--out", str(tmp_path / "elsewhere")])
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        vs.main()
    assert stop.value.code == 1 and "no report for" in capsys.readouterr().err and not (tmp_path / "elsewhere").exists()


def test_the_command_line_refuses_outside_the_val_reports_clean_commit(vs, tmp_path):
    arguments = _write(vs, tmp_path, _reports(vs))
    done = subprocess.run([sys.executable, str(EXPERIMENTS / "val_selection.py"), *arguments], capture_output=True, text=True, timeout=300)
    assert done.returncode == 1 and f"val reports' commit {COMMIT}" in done.stderr and done.stdout == ""
    assert not (tmp_path / "out").exists()


# --- the platform rule inherited from step 1's design ---------------------------------------------------------------------------


def _hashed(fields):
    """A recorded fingerprint whose fields reproduce its platform_fingerprint, as train_agent.platform_fields writes it."""
    import hashlib

    return {**fields, "platform": "Linux-x", "platform_fingerprint": hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()}


ARITHMETIC = {"python": "3.12.13", "simd": "AVX2", "torch": "2.5.1", "distributions_sha256": "d" * 64,
              "arithmetic_canary": {"size": "full", "weights_sha256": "e" * 64}}  # fmt: skip


def _on_recorded_platform(vs, change=None):
    """Reports whose jobs record full fingerprints; change(fields) alters one job's fields (f0.03's seed 102 at noise 0.2, both agents)."""
    reports = _reports(vs)
    good = _hashed(ARITHMETIC)
    for report in reports:
        report["platform_fingerprint"] = good["platform_fingerprint"]
        for run in report["runs"]:
            run["host"]["fingerprint"] = dict(good)
    if change is not None:
        odd = _hashed(change(json.loads(json.dumps(ARITHMETIC))))
        for run in reports[3]["runs"]:
            if run["seed"] == SEEDS[2] and run["sigma"] == 0.2:
                run["host"]["fingerprint"], run["fingerprint_matches_launch"] = dict(odd), False
    probe = PROBE | {"runs": [{"host": {"fingerprint": {"platform_fingerprint": good["platform_fingerprint"]}}}] * 2}
    return reports, probe


def test_under_step_1s_arithmetic_rule_a_package_list_flip_is_val_platform_and_listed(vs):
    reports, probe = _on_recorded_platform(vs, lambda f: f | {"distributions_sha256": "f" * 64})
    lines, result = _select(vs, reports, step1=STEP1 | {"design": "2026-11-30b"}, probe=probe)
    notes = [line for line in lines if line.startswith("note probe-set-arithmetic")]
    assert len(notes) == 2 and all("distributions_sha256" in line for line in notes)  # both agents of the one process
    assert result["platform_fingerprint"] == reports[0]["platform_fingerprint"]
    assert any("platform rule probe-set-arithmetic" in line for line in lines)


def test_under_step_1s_arithmetic_rule_any_other_field_is_refused(vs):
    reports, probe = _on_recorded_platform(vs, lambda f: f | {"simd": "AVX512"})
    with pytest.raises(ValueError, match="in a field other than"):
        _select(vs, reports, step1=STEP1 | {"design": "2026-11-30b"}, probe=probe)
    reports, probe = _on_recorded_platform(vs, lambda f: f | {"distributions_sha256": "f" * 64, "arithmetic_canary": {"size": "full", "weights_sha256": "0" * 64}})
    with pytest.raises(ValueError, match="in a field other than"):
        _select(vs, reports, step1=STEP1 | {"design": "2026-11-30b"}, probe=probe)


def test_under_the_strict_design_a_package_list_flip_is_still_refused(vs):
    reports, probe = _on_recorded_platform(vs, lambda f: f | {"distributions_sha256": "f" * 64})
    with pytest.raises(ValueError, match="platform fingerprints, not one"):
        _select(vs, reports, step1=STEP1, probe=probe)


def test_a_job_whose_fields_do_not_reproduce_its_fingerprint_is_refused(vs):
    reports, probe = _on_recorded_platform(vs, lambda f: f | {"distributions_sha256": "f" * 64})
    for run in reports[3]["runs"]:
        if not run["fingerprint_matches_launch"]:
            run["host"]["fingerprint"]["platform_fingerprint"] = "9" * 64  # the recorded fields no longer hash to it
    with pytest.raises(ValueError, match="in a field other than"):
        _select(vs, reports, step1=STEP1 | {"design": "2026-11-30b"}, probe=probe)


def test_launches_on_two_fingerprints_are_refused_under_either_rule(vs):
    reports, probe = _on_recorded_platform(vs)
    reports[5]["platform_fingerprint"] = "8" * 64
    for design in ("2026-11-30", "2026-11-30b"):
        with pytest.raises(ValueError, match="the launches carry 2 platform fingerprints"):
            _select(vs, reports, step1=STEP1 | {"design": design}, probe=probe)


def test_the_selection_may_run_from_a_later_commit_with_the_same_training_code(vs, tmp_path):
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "train_agent.py").write_text("x = 1\n")
    (tmp_path / "experiments" / "val_selection.py").write_text("rule = 1\n")
    git("add", ".")
    git("commit", "-qm", "val")
    val = git("rev-parse", "HEAD")
    (tmp_path / "experiments" / "val_selection.py").write_text("rule = 2\n")
    git("commit", "-qam", "selection rule")
    later = git("rev-parse", "HEAD")
    assert vs.same_training_code(val, later, tmp_path)
    (tmp_path / "experiments" / "train_agent.py").write_text("x = 2\n")
    git("commit", "-qam", "training change")
    assert not vs.same_training_code(val, git("rev-parse", "HEAD"), tmp_path)
    assert not vs.same_training_code(later, val, tmp_path)  # not a descendant


def test_check_code_refuses_dirty_code_and_unrelated_commits(vs):
    with pytest.raises(ValueError, match="uncommitted code"):
        vs.check_code(CODE | {"dirty": True}, COMMIT)
    with pytest.raises(ValueError, match="or a later commit with the same training code"):
        vs.check_code(CODE | {"commit": "d" * 40}, COMMIT)
    vs.check_code(CODE, COMMIT)
