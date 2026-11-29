"""Line B's test scorer on synthetic test reports: the primary verdicts and their fixed sentences, the sign-flip test a "lower" or
"higher" also needs, the pooled worst, the floor,
the refused equivalences, "both near the reference", the noise-0.2 secondary, the reference rows, the matched arms' Holm reading,
the flags, the preregistration pins, the refusals and the command line."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
FP = "a" * 64
LENGTH = 24_000
U, R = {0.0: 0.40, 0.2: 0.45}, {0.0: 0.30, 0.2: 0.35}
SHARED = {"total_quarters": LENGTH, "learning_starts": 1_000, "alpha_lr": 2e-3, "log_alpha_range": [-12.0, 2.0]}
OWN = {"oc-sac": {"temperature": "fixed", "alpha": 0.1}, "sac": {"temperature": "auto", "target_fraction": 0.89, "critic_entropy": 0.0}}
MATCHED = {"oc-sac": {"temperature": "fixed", "alpha": 0.1}, "sac": {"temperature": "fixed", "alpha": 0.0145, "critic_entropy": 0.0}}
JITTER = [1.0, -1.0] * 5  # a per-seed spread with mean exactly 0
OWN_SHA = "f" * 64  # the scorer's SHA-256 the in-process tests pass
COMMIT = "c" * 40
PREREG = f"seeds: 1000\nscore_line_b_sha256: {OWN_SHA}\nval_commit: {COMMIT[:12]}\n"
GREEDY, CYCLING = "greedy", "tuned-rotation[8q,first 2q]"
REFERENCE_RATES = {0.0: {GREEDY: [0.36, 0.38], CYCLING: [0.33, 0.35]}, 0.2: {GREEDY: [0.42, 0.44], CYCLING: [0.40, 0.40]}}


def _module(name):
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(EXPERIMENTS))


@pytest.fixture
def sc():
    return _module("score_line_b")


def _selection(n=10, not_launched=(), flags=None):
    vs = _module("val_selection")
    blocks = [list(range(1000 + i * n, 1000 + (i + 1) * n)) for i in range(3)]
    arms = [vs._arm("primary", blocks[0], LENGTH, own=OWN)]
    for i, variant in enumerate(("oc-sac", "sac"), start=1):
        arm = vs._arm(f"matched-{variant}", blocks[i], LENGTH, shared=MATCHED[variant])
        if arm["arm"] in not_launched:
            arm |= {"launched": False, "reason": not_launched[arm["arm"]]}
        arms.append(arm)
    for arm in arms:
        arm["flags"] = list((flags or {}).get(arm["arm"], []))
    return {"failed": False, "arms": arms, "length": LENGTH, "platform_fingerprint": FP, "shared_settings": SHARED,
            "test": {"first_seed": 1000, "episodes": 2, "sigmas": [0.0, 0.2], "margin": 0.01},
            "chosen": {"oc-sac": "c-given fixed 0.1", "sac": "c-given learned c=0.89 critic-entropy 0"},
            "val_commit": COMMIT, "score_line_b_sha256": OWN_SHA, "bias_bound": {"passes": True}, "resolution": {"coarser_than_m": False}}  # fmt: skip


def _report(arm, rate, name, prereg=None):
    """One test report of an arm; rate(variant, sigma, index) is a run's failure rate by the seed's index in the block, None for a diverged run."""
    runs = []
    for sigma in (0.0, 0.2):
        for index, seed in enumerate(arm["seeds"]):
            for job, variant in enumerate(("oc-sac", "sac"), start=1):
                host = {"pid": 7_000 + seed + int(100 * sigma), "job_in_process": job, "cpu": "x",
                        "fingerprint": {"platform_fingerprint": FP, "arithmetic_canary": {"size": "full"}}}  # fmt: skip
                run = {"variant": variant, "sigma": sigma, "seed": seed, "host": host, "fingerprint_matches_launch": True}
                value = rate(variant, sigma, index)
                if value is None:
                    run |= {"diverged": "critic loss is not finite (nan); training diverged", "diverged_at_decision": 2_000}
                else:
                    run |= {"expected_failure_rate": [value, value], "alpha_path": [0.05, 0.02]}
                runs.append(run)
    config = {v: {**SHARED, "entropy": "pushforward" if v == "oc-sac" else "action", "drug_embedding": "mechanism", **arm["configuration"][v]}
              for v in ("oc-sac", "sac")}  # fmt: skip
    return {"_path": name, "report_schema": 3, "condition": "c-given", "platform": "hpc-a", "platform_fingerprint": FP,
            "prereg_sha256": prereg or hashlib.sha256(name.encode()).hexdigest(),
            "args": {"tier": "test", "sigmas": [0.0, 0.2], "seeds": list(arm["seeds"]), "delay": None, "lam": None, "episodes": 2},
            "git": {"commit": "e" * 40, "dirty": False, "code_diff_sha256": None}, "evaluation_episode_seeds": [11, 12],
            "class_structure": {"class_sizes": [8, 5, 4, 2, 1]}, "sac_config": config, "pairing_defects": [], "runs": runs,
            "baselines": {str(s): {"uniform": {"expected_failure_rate": [U[s]] * 2}, "oracle[replans every quarter]": {"expected_failure_rate": [R[s]] * 2},
                                   **{name: {"expected_failure_rate": rates} for name, rates in REFERENCE_RATES[s].items()}} for s in (0.0, 0.2)}}  # fmt: skip


def _shifted(base, spread, sac=0.33):
    """OC-SAC at SAC's rate plus base + spread x JITTER per seed, at both noise levels."""
    return lambda v, s, k: sac + base + spread * JITTER[k] if v == "oc-sac" else sac


def _reports(selection, primary, matched=None):
    rates = {"primary": primary} | (matched or {})
    return [_report(arm, rates.get(arm["arm"], _shifted(0.0, 0.002)), f"train_test_{arm['arm']}.json") for arm in selection["arms"] if arm["launched"]]


def _score(sc, selection, reports, prereg=PREREG):
    named = next((r["prereg_sha256"] for r in reports if r["_path"] == "train_test_primary.json"), "0" * 64)
    return sc.score(selection, reports, {}, OWN_SHA, prereg, named)


# --- the primary verdict -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("base, spread, verdict", [(-0.03, 0.002, "lower"), (-0.005, 0.001, "lower, by less than m"), (0.03, 0.002, "higher"),
                                                   (0.005, 0.001, "higher, by less than m"), (0.0, 0.002, "equivalent"), (0.0, 0.05, "inconclusive")])  # fmt: skip
def test_the_primary_verdict_follows_the_95_and_90_percent_intervals(sc, base, spread, verdict):
    selection = _selection()
    lines, result = _score(sc, selection, _reports(selection, _shifted(base, spread)))
    assert result["verdict"] == verdict
    d = base + spread * np.asarray(JITTER)
    half95, half90 = (q * np.std(d, ddof=1) / np.sqrt(10) for q in (2.262157, 1.833113))
    assert result["primary"]["ci95"] == pytest.approx([np.mean(d) - half95, np.mean(d) + half95], abs=1e-6)
    assert result["primary"]["ci90"] == pytest.approx([np.mean(d) - half90, np.mean(d) + half90], abs=1e-6)
    assert result["primary"]["iqm"] == pytest.approx(np.mean(np.sort(d)[2:8]))
    assert result["primary"]["probability_oc_sac_fails_less"] == pytest.approx(np.mean(d < 0))  # SAC is constant, so over all pairs of runs
    (line,) = [line for line in lines if line.startswith("primary (noise 0")]
    assert f"-> {verdict}" in line and "IQM" in line and "P(an OC-SAC run fails less than a SAC run)" in line
    assert "the two selections differ" not in line  # the selection's flags only
    assert f"verdict sentence: {sc.VERDICT_SENTENCES[verdict].format(than=sc.COMPARATOR + ', at L*')}" in lines
    assert result["sentence"] == sc.sentence(verdict, False) and "drug-entropy SAC tuned at parity, on (8, 5, 4, 2, 1), at L*" in result["sentence"]


@pytest.mark.parametrize("base, spread, verdict", [(-0.03, 0.002, "lower"), (-0.005, 0.001, "lower, by less than m"), (0.03, 0.002, "higher"),
                                                   (0.005, 0.001, "higher, by less than m"), (0.0, 0.002, "equivalent"), (0.0, 0.05, "inconclusive")])  # fmt: skip
def test_where_the_sign_flip_test_agrees_with_the_t_interval_the_verdicts_are_unchanged(sc, base, spread, verdict):
    selection = _selection()
    lines, result = _score(sc, selection, _reports(selection, _shifted(base, spread)))
    flip = result["primary"]["sign_flip"]
    assert result["verdict"] == verdict == sc.tuned_verdict(result["primary"])
    assert flip["method"] == "exact over all 2^10 sign vectors" and flip["vectors"] == 1024
    if base != 0.0:  # every seed's d has the one sign: only the all-plus and all-minus vectors are as extreme
        assert flip["p"] == 2 / 1024
    else:  # d alternates +-spread with mean exactly 0, so every sign vector is as extreme; equivalence and inconclusive do not read it
        assert flip["p"] == 1.0
    assert not any("refused" in flag for flag in result["flags"])
    (line,) = [line for line in lines if line.startswith("primary (noise 0")]
    assert f"; paired sign-flip test p = {flip['p']:.4g} (exact over all 2^10 sign vectors) -> {verdict}" in line


@pytest.mark.parametrize("word, side", [("lower", "below"), ("higher", "above")])
def test_a_skewed_d_whose_t_interval_excludes_0_where_the_sign_flip_test_does_not_reject_is_inconclusive(sc, word, side):
    """The skew pooled-worst imputation gives: the comparator diverged on 4 of 10 seeds, d = 0.03 there, +-0.001 elsewhere."""
    worse = "sac" if word == "lower" else "oc-sac"

    def rate(variant, sigma, k):
        if k < 4:
            return None if variant == worse and sigma == 0.0 else 0.37  # the diverged run takes the pooled worst, uniform's 0.40
        if variant == worse:
            return 0.33
        return 0.329 if k < 7 else 0.331

    selection = _selection()
    lines, result = _score(sc, selection, _reports(selection, rate, {"matched-oc-sac": _shifted(-0.03, 0.002), "matched-sac": _shifted(-0.02, 0.002)}))
    sign = -1.0 if word == "lower" else 1.0
    d = np.array([0.03] * 4 + [0.001] * 3 + [-0.001] * 3) * sign
    np.testing.assert_allclose(result["primary"]["d"], d, atol=1e-12)
    assert sc.tuned_verdict(result["primary"]) == word  # the t-interval alone excludes 0, outside the margin
    half = 2.262157 * np.std(d, ddof=1) / np.sqrt(10)
    assert abs(np.mean(d)) > half  # the 95% t-interval excludes 0
    signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * 10)).reshape(10, -1).T
    p = np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12)  # 84 of the 1024 sign vectors, independently enumerated
    assert result["primary"]["sign_flip"]["p"] == pytest.approx(p) == 84 / 1024 and p > 0.05
    reason = (f"{word} refused: the 95% t-interval lies {side} 0 but the paired sign-flip test does not reject at 0.05 "
              f"(p = {p:.4g}, exact over all 2^10 sign vectors)")  # fmt: skip
    assert result["verdict"] == "inconclusive" and result["flags"][-1] == reason
    (line,) = [line for line in lines if line.startswith("primary (noise 0")]
    assert line.endswith(f"-> inconclusive; {reason}")
    assert result["sentence"] == sc.sentence("inconclusive", False) and "the paired sign-flip test does not reject at 0.05" in result["sentence"]
    assert result["matched"]["reading"] is None  # the attribution waits for a lower or higher verdict, which this is not


def test_the_sign_flip_test_enumerates_up_to_2_16_sign_vectors_and_draws_100_000_above(sc):
    import itertools

    d = [0.013, -0.002, 0.007, 0.0005, -0.011, 0.004]
    brute = np.mean([abs(np.dot(s, d)) >= abs(sum(d)) - 1e-12 for s in itertools.product((-1.0, 1.0), repeat=len(d))])
    assert sc.sign_flip(d)["p"] == pytest.approx(brute) and sc.sign_flip(d)["vectors"] == 64
    assert sc.sign_flip([0.1, 0.1, -0.1, 0.1])["p"] == 10 / 16  # sums equal up to rounding count as ties: |sum| >= 0.2 on 10 of 16
    assert sc.sign_flip([0.0] * 5)["p"] == 1.0
    exact = sc.sign_flip([0.01] * 16)
    assert exact == {"p": 2 / 2**16, "method": "exact over all 2^16 sign vectors", "vectors": 2**16}
    drawn = sc.sign_flip([0.01] * 17)
    signs = np.random.default_rng(0).choice([-1.0, 1.0], size=(100_000, 17))
    extreme = int(np.sum(np.abs(signs @ np.full(17, 0.01)) >= 0.17 - 1e-12))
    assert drawn == {"p": (1 + extreme) / 100_001, "method": "100 000 random sign vectors, seed 0", "vectors": 100_000}
    assert sc.sign_flip([0.01] * 17) == drawn  # seeded, so repeatable


def test_one_fixed_sentence_per_verdict_and_the_rider_where_step_1_resolved_more_coarsely_than_m(sc):
    assert set(sc.VERDICT_SENTENCES) == {"lower", "lower, by less than m", "higher", "higher, by less than m", "equivalent", "inconclusive", "not tested"}
    selection = _selection() | {"resolution": {"coarser_than_m": True}}
    lines, result = _score(sc, selection, _reports(selection, _shifted(-0.03, 0.002)))
    rider = "at L*, whose convergence is resolved to 0.05 of the replanner's gain, coarser than m"
    assert result["rider"] is True and result["sentence"].startswith(f"OC-SAC's stochastic policy fails less than {sc.COMPARATOR}, {rider}:")
    assert all(rider in sc.sentence(verdict, True) and rider not in sc.sentence(verdict, False) for verdict in sc.VERDICT_SENTENCES)


def test_a_diverged_run_takes_the_pooled_worst_over_both_agents_in_the_difference_and_its_own_worst_in_its_row(sc):
    def rate(variant, sigma, k):
        if (variant, sigma, k) == ("oc-sac", 0.0, 0):
            return None
        if (variant, sigma, k) == ("sac", 0.0, 3):
            return 0.45
        return 0.33 - 0.002 * k if variant == "oc-sac" else 0.34

    selection = _selection()
    lines, result = _score(sc, selection, _reports(selection, rate))
    assert result["primary"]["d"][0] == pytest.approx(0.45 - 0.34)  # the pooled worst comes from SAC's run, above uniform
    assert result["primary"]["d"][3] == pytest.approx(0.33 - 0.006 - 0.45)
    own = result["agents"]["oc-sac"]["0.0"]
    assert own["mean"] == pytest.approx(np.mean([0.40] + [0.33 - 0.002 * k for k in range(1, 10)]))  # max(uniform, its own worst)
    assert own["diverged"] == 1 and own["learned"] == 9 and own["runs"] == 10
    assert result["agents"]["sac"]["0.0"]["learned"] == 9  # SAC's 0.45 run captures no gain
    assert own["learned_ci95"] == pytest.approx(_module("score_line_b").clopper_pearson(9, 10))


def test_the_clopper_pearson_interval_matches_published_values(sc):
    assert sc.clopper_pearson(5, 10) == pytest.approx([0.187086, 0.812914], abs=1e-6)
    assert sc.clopper_pearson(0, 10) == pytest.approx([0.0, 0.308497], abs=1e-6)
    assert sc.clopper_pearson(10, 10) == pytest.approx([0.691503, 1.0], abs=1e-6)


def test_below_the_floor_on_the_test_baselines_line_b_is_not_tested_and_no_difference_is_computed(sc):
    selection = _selection()
    reports = _reports(selection, _shifted(-0.03, 0.002))
    for report in reports:
        report["baselines"]["0.0"]["uniform"]["expected_failure_rate"] = [0.315, 0.315]
    lines, result = _score(sc, selection, reports)
    assert result["verdict"] == "not tested" and not {"primary", "secondary", "agents", "matched"} & set(result)
    assert any(line.startswith("floor: at noise 0") and line.endswith("NOT TESTED") for line in lines)
    assert not any(line.startswith(("primary", "secondary", "matched arm", "attribution")) for line in lines)


def test_an_equivalence_with_both_agents_near_the_reference_says_so(sc):
    selection = _selection()
    lines, result = _score(sc, selection, _reports(selection, _shifted(0.0, 0.002, sac=0.305)))
    assert result["verdict"] == "equivalent" and result["flags"][0] == "both near the reference"
    assert all(result["agents"][v]["0.0"]["share_ci95"][0] >= 0.9 for v in ("oc-sac", "sac"))
    assert any(line.startswith("primary") and line.endswith("-> equivalent; both near the reference") for line in lines)
    _, result = _score(sc, selection, _reports(selection, _shifted(-0.005, 0.001, sac=0.305)))  # lower by less than m, also inside the margin
    assert result["verdict"] == "lower, by less than m" and "both near the reference" in result["flags"]
    _, result = _score(sc, selection, _reports(selection, _shifted(0.0, 0.002, sac=0.33)))  # shares near 0.7
    assert result["verdict"] == "equivalent" and "both near the reference" not in result["flags"]
    _, result = _score(sc, selection, _reports(selection, _shifted(-0.03, 0.002, sac=0.30)))  # outside the margin: no equivalence to qualify
    assert result["verdict"] == "lower" and "both near the reference" not in result["flags"]


def test_an_equivalence_is_refused_without_the_val_bias_bound_or_with_more_than_a_n_seeds_where_both_agents_diverged(sc):
    selection = _selection() | {"bias_bound": {"passes": False}}
    lines, result = _score(sc, selection, _reports(selection, _shifted(0.0, 0.002)))
    assert result["verdict"] == "not tested" and result["flags"][-1].startswith("equivalent refused: the val selection's bias bound did not pass")
    _, result = _score(sc, selection | {"bias_bound": None}, _reports(selection, _shifted(0.0, 0.002)))
    assert result["verdict"] == "not tested"
    _, result = _score(sc, selection, _reports(selection, _shifted(-0.03, 0.002)))
    assert result["verdict"] == "lower"  # only an equivalence needs the bound

    def diverging(seeds):
        base = _shifted(0.0, 0.002)
        return lambda v, s, k: None if s == 0.0 and k in seeds else base(v, s, k)

    selection = _selection()
    lines, result = _score(sc, selection, _reports(selection, diverging({0})))
    assert result["verdict"] == "equivalent" and result["both_diverged"] == 1 and result["allowance"] == 1  # a(10) = 1
    assert any(line.startswith("both agents diverged on 1 of 10 primary test seeds at noise 0, a(n) = max(1, floor(n / 10)) = 1") for line in lines)
    lines, result = _score(sc, selection, _reports(selection, diverging({0, 1})))
    assert result["verdict"] == "inconclusive" and result["both_diverged"] == 2 and result["primary"]["d"][:2] == [0.0, 0.0]
    assert result["flags"][-1] == "equivalent refused: both agents diverged on 2 test seeds, more than a(n) = 1"
    assert any(line.startswith("primary") and line.endswith("-> inconclusive; equivalent refused: both agents diverged on 2 test seeds, more than a(n) = 1")
               for line in lines)  # fmt: skip
    assert sc.allowance(10) == 1 and sc.allowance(19) == 1 and sc.allowance(20) == 2 and sc.allowance(63) == 6


def test_the_reference_rows_sit_beside_the_agents_with_the_same_interval_and_runs_learned(sc):
    selection = _selection()
    lines, result = _score(sc, selection, _reports(selection, _shifted(-0.03, 0.002)))
    greedy, cycling = result["references"]["myopic greedy"]["0.0"], result["references"]["tuned cycling"]["0.0"]
    half = 12.706205 * np.std([0.36, 0.38], ddof=1) / np.sqrt(2)  # t_0.975,1 over the two evaluation episodes
    assert greedy["name"] == GREEDY and greedy["mean"] == pytest.approx(0.37) and greedy["ci95"] == pytest.approx([0.37 - half, 0.37 + half], abs=1e-5)
    assert greedy["share_of_replanner_gain"] == pytest.approx(0.3) and greedy["learned"] == 0 and greedy["runs"] == 1 and greedy["episodes"] == 2
    assert cycling["name"] == CYCLING and cycling["share_of_replanner_gain"] == pytest.approx(0.6) and cycling["learned"] == 1
    assert cycling["learned_ci95"] == pytest.approx(sc.clopper_pearson(1, 1))
    block = lines[lines.index(next(line for line in lines if line.startswith("each agent at its val selection"))) + 1 :][:8]
    assert [line.split(" at noise")[0].strip() for line in block] == ["oc-sac", "sac", f"reference tuned cycling ({CYCLING})", f"reference myopic greedy ({GREEDY})"] * 2
    assert all("95% interval" in line and "learned" in line for line in block)
    assert "over 2 evaluation episodes, one deterministic policy" in block[3] and "over 10 seeds" in block[0]


def test_the_noise_0_2_secondary_carries_intervals_and_no_verdict_word(sc):
    def rate(variant, sigma, k):
        if sigma == 0.2:
            return 0.40 - 0.03 + 0.002 * JITTER[k] if variant == "oc-sac" else 0.40
        return 0.33 + 0.002 * JITTER[k] if variant == "oc-sac" else 0.33

    selection = _selection()
    lines, result = _score(sc, selection, _reports(selection, rate))
    assert result["secondary"]["mean"] == pytest.approx(-0.03) and result["secondary"]["ci95"][1] < 0
    (line,) = [line for line in lines if line.startswith("secondary")]
    assert "->" not in line and "90% interval" in line and "no verdict" in line
    assert result["agents"]["sac"]["0.2"]["share_of_replanner_gain"] == pytest.approx((0.45 - 0.40) / 0.10)


def test_the_primary_line_carries_the_selections_flags(sc):
    selection = _selection(flags={"primary": ["the two selections differ in critic construction", "sac's selection x was not qualified at step 1"]})
    lines, result = _score(sc, selection, _reports(selection, _shifted(-0.03, 0.002)))
    (line,) = [line for line in lines if line.startswith("primary")]
    assert line.endswith("-> lower; the two selections differ in critic construction; sac's selection x was not qualified at step 1")
    assert any(line.startswith("at equal treatment cost: not tested") for line in lines)


# --- the matched arms ----------------------------------------------------------------------------------------------------------


def test_holms_step_down_tests_the_smallest_p_at_half_the_level_first(sc):
    assert [s["rejected"] for s in sc.holm({"a": {"p": 0.03}, "b": {"p": 0.04}}).values()] == [False, False]
    assert sc.holm({"a": {"p": 0.02}, "b": {"p": 0.04}}) == {"a": {"threshold": 0.025, "rejected": True}, "b": {"threshold": 0.05, "rejected": True}}
    assert sc.holm({"a": {"p": 0.06}, "b": {"p": 0.02}}) == {"b": {"threshold": 0.025, "rejected": True}, "a": {"threshold": 0.05, "rejected": False}}
    assert sc.holm({"a": {"p": 0.04}}) == {"a": {"threshold": 0.05, "rejected": True}}  # one arm alone is tested at 5%


@pytest.mark.parametrize("oc_arm, sac_arm, reading", [
    (_shifted(-0.03, 0.002), _shifted(-0.02, 0.002), "due to the entropy space, including its range"),
    (_shifted(0.0, 0.002), _shifted(0.001, 0.002), "equivalent in the entropy space, including its range"),
    (_shifted(-0.03, 0.002), _shifted(0.0, 0.05), "the entropy space, including its range, and the temperature level not separated"),
    (_shifted(0.03, 0.002), _shifted(0.02, 0.002), "the entropy space, including its range, and the temperature level not separated"),  # against the tuned sign
])  # fmt: skip
def test_the_matched_reading_follows_the_design_outcome(sc, oc_arm, sac_arm, reading):
    selection = _selection()
    lines, result = _score(sc, selection, _reports(selection, _shifted(-0.03, 0.002), {"matched-oc-sac": oc_arm, "matched-sac": sac_arm}))
    assert result["matched"]["reading"] == reading
    assert set(result["matched"]["arms"]) == {"matched-oc-sac", "matched-sac"}
    assert any(line.startswith("attribution (Holm at 0.05 across 2 matched arm(s))") and line.endswith(reading) for line in lines)
    assert sum(line.startswith("matched arm matched-") and "Holm threshold" in line for line in lines) == 2


@pytest.mark.parametrize("tuned, verdict", [(_shifted(0.0, 0.002), "equivalent"), (_shifted(0.0, 0.05), "inconclusive")])
def test_the_matched_reading_waits_for_a_lower_or_higher_tuned_verdict(sc, tuned, verdict):
    selection = _selection()
    lines, result = _score(sc, selection, _reports(selection, tuned, {"matched-oc-sac": _shifted(-0.03, 0.002), "matched-sac": _shifted(-0.02, 0.002)}))
    assert result["verdict"] == verdict and result["matched"]["reading"] is None and set(result["matched"]["arms"]) == {"matched-oc-sac", "matched-sac"}
    assert any(line == f"attribution: not read, since the tuned verdict is {verdict!r}, not lower or higher; the matched arms above are descriptive" for line in lines)
    _, result = _score(sc, selection, _reports(selection, _shifted(-0.005, 0.001), {"matched-oc-sac": _shifted(-0.03, 0.002), "matched-sac": _shifted(-0.02, 0.002)}))
    assert result["verdict"] == "lower, by less than m" and result["matched"]["reading"] == "due to the entropy space, including its range"


def test_with_one_arm_not_launched_the_attribution_reads_from_the_other_alone(sc):
    reason = "its matched alpha is 0, where the two agents are identical and the contrast is 0; the attribution reads from the other arm alone"
    selection = _selection(not_launched={"matched-oc-sac": reason}, flags={"matched-sac": ["sac's selection y was not qualified at step 1"]})
    reports = _reports(selection, _shifted(-0.03, 0.002), {"matched-sac": _shifted(-0.02, 0.002)})
    assert len(reports) == 2
    lines, result = _score(sc, selection, reports)
    assert result["matched"]["reading"] == "due to the entropy space, including its range" and result["matched"]["arms"]["matched-sac"]["threshold"] == 0.05
    assert any(line.startswith("matched arm matched-oc-sac") and line.endswith(f"not launched, {reason}") for line in lines)
    (arm_line,) = [line for line in lines if line.startswith("matched arm matched-sac")]
    (reading,) = [line for line in lines if line.startswith("attribution")]
    assert arm_line.endswith("; sac's selection y was not qualified at step 1") and "the other not launched" in reading
    assert reading.endswith("due to the entropy space, including its range; sac's selection y was not qualified at step 1")


def test_with_one_configuration_selected_no_matched_arm_runs(sc):
    same = "both agents selected the same configuration, so no companion runs"
    selection = _selection(not_launched={"matched-oc-sac": same, "matched-sac": same})
    lines, result = _score(sc, selection, _reports(selection, _shifted(0.0, 0.002)))
    assert result["matched"] == {"arms": {}, "reading": None}
    assert any(line.startswith("attribution: no matched arm ran") for line in lines)


# --- refusals and the command line ------------------------------------------------------------------------------------------------


def _refused(sc, edit, match, selection=None):
    selection = selection or _selection()
    reports = _reports(selection, _shifted(-0.03, 0.002))
    edited = edit(reports)  # a new list, or None when the reports were edited in place
    reports = edited if isinstance(edited, list) else reports
    with pytest.raises(ValueError, match=match):
        _score(sc, selection, reports)


def test_the_scorer_refuses_until_every_launched_arms_report_is_present_and_checks_each_before_any_value(sc):
    def configuration(r):
        r[0]["sac_config"]["sac"]["target_fraction"] = 0.77

    def shared(r):
        for variant in ("oc-sac", "sac"):
            r[1]["sac_config"][variant]["total_quarters"] = 48_000

    def fingerprint(r):
        r[2]["runs"][3]["host"]["fingerprint"]["platform_fingerprint"] = r[2]["runs"][2]["host"]["fingerprint"]["platform_fingerprint"] = "b" * 64

    def baselines(r):
        r[2]["baselines"]["0.2"]["uniform"]["expected_failure_rate"] = [0.46, 0.46]

    def canary(r):
        for run in r[1]["runs"][:2]:
            run["host"]["fingerprint"]["arithmetic_canary"]["size"] = "tiny"

    _refused(sc, lambda r: r[:-1], "no report for arm matched-sac")
    _refused(sc, lambda r: r[1:], "no report for arm primary")
    _refused(sc, lambda r: r + [json.loads(json.dumps(r[0]))], "two reports for arm primary")
    _refused(sc, lambda r: r[0]["args"].update(seeds=list(range(1000, 1009)) + [1100]), "not the block of any launched arm")
    _refused(sc, configuration, "not arm primary's")
    _refused(sc, shared, "shared settings")
    _refused(sc, fingerprint, "platform fingerprint")
    _refused(sc, baselines, "baselines uniform at noise 0.2 differ")
    _refused(sc, lambda r: r[1]["git"].update(dirty=True), "uncommitted")
    _refused(sc, lambda r: r[1]["args"].update(tier="val"), "test-tier")
    _refused(sc, lambda r: r[1]["args"].update(episodes=10), "episodes")
    _refused(sc, lambda r: r[1].update(prereg_sha256=r[0]["prereg_sha256"]), "one preregistration")
    _refused(sc, lambda r: r[1].update(prereg_sha256=None), "names no preregistration")
    _refused(sc, lambda r: r[1].update(evaluation_episode_seeds=[11, 13]), "evaluation episodes")
    _refused(sc, lambda r: r[1]["runs"].pop(), "pairing defects")
    _refused(sc, canary, "reduced arithmetic canary")
    not_launched = _selection(not_launched={"matched-sac": "its matched alpha is 0"})
    extra = _report(_selection()["arms"][2], _shifted(0.0, 0.002), "train_test_extra.json")
    _refused(sc, lambda r: r + [extra], "not the block of any launched arm", selection=not_launched)  # a report for an arm that was not launched
    with pytest.raises(ValueError, match="did not fail and set the test arms"):
        sc.selection_result(json.dumps({"failed": True, "not_tested": True}))


def test_the_scorer_refuses_unless_the_preregistration_pins_it_and_the_val_commit_and_names_the_primary_report(sc):
    selection = _selection()
    reports = _reports(selection, _shifted(-0.03, 0.002))
    for prereg, match in ((PREREG.replace(OWN_SHA, "e" * 64), "not the preregistered"), (f"val_commit: {COMMIT}\n", "one `score_line_b_sha256:` line"),
                          (PREREG + f"score_line_b_sha256: {OWN_SHA}\n", "one `score_line_b_sha256:` line"),
                          (PREREG.replace(COMMIT[:12], "d" * 12), "not the preregistered val_commit"),
                          (f"  score_line_b_sha256: {OWN_SHA}\nval_commit: {COMMIT}\n", "one `score_line_b_sha256:` line")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            _score(sc, selection, reports, prereg)
    with pytest.raises(ValueError, match="the val selection pinned"):
        _score(sc, selection | {"score_line_b_sha256": "e" * 64}, reports)
    with pytest.raises(ValueError, match="another preregistration than the one given"):
        sc.score(selection, reports, {}, OWN_SHA, PREREG, "0" * 64)


def test_the_command_line_prints_its_own_sha256_and_refuses_with_exit_1(sc, tmp_path):
    script = EXPERIMENTS / "score_line_b.py"
    own = hashlib.sha256(script.read_bytes()).hexdigest()
    prereg = tmp_path / "prereg.yaml"
    prereg.write_text(f"score_line_b_sha256: {own}\nval_commit: {COMMIT}\n", encoding="utf-8")
    named = hashlib.sha256(prereg.read_bytes()).hexdigest()
    selection = _selection() | {"score_line_b_sha256": own}
    selection_file = tmp_path / "selection.txt"
    selection_file.write_text("selection lines\n" + json.dumps(selection) + "\n", encoding="utf-8")
    paths = []
    for report in _reports(selection, _shifted(-0.03, 0.002)):
        if report["_path"] == "train_test_primary.json":
            report["prereg_sha256"] = named
        path = tmp_path / report.pop("_path")
        path.write_text(json.dumps(report), encoding="utf-8")
        paths.append(str(path))
    command = [sys.executable, str(script), "--selection", str(selection_file), "--prereg", str(prereg)]
    done = subprocess.run([*command, *paths], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    printed = done.stdout.splitlines()
    assert printed[0] == f"scorer experiments/score_line_b.py sha256 {own}" and json.loads(printed[-1])["scorer_sha256"] == own
    assert json.loads(printed[-1])["verdict"] == "lower" and sum(line.startswith("input ") for line in printed) == 5
    refused = subprocess.run([*command, *paths[:-1]], capture_output=True, text=True, timeout=300)
    assert refused.returncode == 1 and "no report for arm matched-sac" in refused.stderr and refused.stdout == ""
    prereg.write_text(f"score_line_b_sha256: {'e' * 64}\nval_commit: {COMMIT}\n", encoding="utf-8")
    refused = subprocess.run([*command, *paths], capture_output=True, text=True, timeout=300)
    assert refused.returncode == 1 and "is not the preregistered" in refused.stderr and refused.stdout == ""
