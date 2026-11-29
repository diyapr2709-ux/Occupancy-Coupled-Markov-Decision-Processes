"""The step-1 design table: the 2026-11-26 design reproduces the stored verdict, and the 2026-11-30 design's rules on synthetic reports."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
STORED = ROOT / "runs/dev_protocol/step1_20261128_check.txt"
SIX = ["train_20261126_021647_41464", "train_20261126_052546_10716", "train_20261126_052540_28240",
       "train_20261126_052545_6788", "train_20261126_052547_23908", "train_20261126_052545_12828"]  # fmt: skip
U, R = 0.40, 0.30


@pytest.fixture
def protocol():
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        import check_dev_protocol
    finally:
        sys.path.remove(str(EXPERIMENTS))
    return check_dev_protocol


def test_the_table_holds_both_designs_and_the_default_is_the_first(protocol):
    v1, v2 = protocol.load_design("2026-11-26"), protocol.load_design("2026-11-30")
    assert v1["lengths"] == [12_000, 24_000, 48_000] and v1["seeds"] == [0, 1, 2, 3, 4] and v1["platform_rule"] == "one"
    assert v2["lengths"] == [12_000, 24_000, 48_000, 96_000] and v2["seeds"] == list(range(40)) and v2["platform_rule"] == "probe-set"
    assert v2["instances"] == [(8, 5, 4, 2, 1)] and len(v2["cells"]) == 19
    coupled = [c for c in v2["cells"] if c.get("critic_entropy", 1.0) == 1.0]
    decoupled = [c for c in v2["cells"] if c.get("critic_entropy", 1.0) == 0.0]
    fixed = sorted(c["alpha"] for c in coupled if c["temperature"] == "fixed")
    assert fixed == [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]  # every fixed val candidate, 0 included
    assert sorted((c["condition"], c["target_fraction"]) for c in coupled if c["temperature"] == "auto") == [("c-given", 0.77), ("c-given", 0.89), ("no-c", 0.89)]
    # the decoupled discrete SAC for every candidate but fixed 0, where there is no entropy bonus to remove
    strip = lambda c: {k: v for k, v in c.items() if k != "critic_entropy"}  # noqa: E731
    assert sorted(map(str, map(strip, decoupled))) == sorted(map(str, (c for c in coupled if not (c["temperature"] == "fixed" and c["alpha"] == 0.0))))
    assert protocol.DEFAULT_DESIGN == "2026-11-26"
    with pytest.raises(ValueError, match="unknown step-1 design"):
        protocol.load_design("2026-01-01")


def test_the_2026_11_26_design_reproduces_the_stored_verdict_line_for_line(protocol):
    reports = protocol._load([ROOT / "runs/train" / f"{name}.json" for name in SIX])
    planner = json.loads((ROOT / "runs/planner/planner_20261126_021418_39820.json").read_text(encoding="utf-8"))
    lines, result = protocol.step1(reports, planner, protocol.load_design("2026-11-26"))
    stored = STORED.read_text(encoding="utf-8").strip().splitlines()
    assert lines == stored[:-1]
    stored_result = json.loads(stored[-1])
    assert result["verdict"] == stored_result["verdict"] == "STOP" and result["instances"] == stored_result["instances"]
    assert result["design"] == "2026-11-26"


def test_converged_length_is_the_old_rule_on_three_lengths_and_extends_to_four(protocol):
    def steps(passing):
        return {ab: {"passes": ab in passing} for ab in [(12, 24), (24, 48), (12, 48), (48, 96), (24, 96), (12, 96)]}

    three = [12, 24, 48]
    assert protocol.converged_length(steps({(12, 24), (24, 48), (12, 48)}), three) == 12
    assert protocol.converged_length(steps({(24, 48)}), three) == 24
    assert protocol.converged_length(steps({(12, 24), (12, 48)}), three) is None  # 24->48 fails: nothing converges
    four = [12, 24, 48, 96]
    assert protocol.converged_length(steps({(24, 48), (48, 96), (24, 96)}), four) == 24
    assert protocol.converged_length(steps({(48, 96)}), four) == 48
    assert protocol.converged_length(steps({(12, 24), (24, 48), (12, 48)}), four) is None  # the last length is never returned


def _run(seed, variant, g, fingerprint, job, length, identical, fixed=True, diverged=False):
    """One run; at fixed temperature 0 (`identical`) both agents end with the same weights, as they do by construction."""
    host = {"pid": 100 + seed, "job_in_process": job, "cpu": "x", "fingerprint": {"platform_fingerprint": fingerprint, "arithmetic_canary": {"size": "full"}}}
    run = {"variant": variant, "sigma": 0.0, "seed": seed, "host": host, "fingerprint_matches_launch": True}
    if diverged:
        return run | {"diverged": "critic loss is not finite (nan); training diverged", "diverged_at_decision": 2_000}
    rate = U - g * (U - R)
    return run | {"expected_failure_rate": [rate, rate],
                  "parameter_sha256": {"initial": f"i{seed}", "after_first_window": f"w{seed}-{fingerprint[:2]}" + ("" if fixed else f"-{length}"),
                                       "final": f"f{seed}-{length}" if identical else f"f{seed}-{variant}-{length}"}}  # fmt: skip


def _report(cell, length, g_oc, g_sac, platform="modal-a", fingerprints=("A" * 64,), n=40):
    cfg = {"temperature": cell["temperature"], "alpha": cell.get("alpha", 0.0), "target_fraction": cell.get("target_fraction", 0.89),
           "critic_entropy": cell.get("critic_entropy", 1.0), "total_quarters": length}  # fmt: skip
    runs = []
    identical = cell["temperature"] == "fixed" and cell.get("alpha", 0.0) == 0.0
    for seed in range(n):
        fp = fingerprints[seed % len(fingerprints)]
        fixed = cell["temperature"] == "fixed"  # a learned temperature's alpha_lr, and so its first window, depends on the length
        runs.append(_run(seed, "oc-sac", g_oc[seed], fp, 2 * seed + 1, length, identical, fixed))
        runs.append(_run(seed, "sac", g_oc[seed] if identical else g_sac[seed], fp, 2 * seed + 2, length, identical, fixed))
    name = f"train_{cell['condition']}_{cell['temperature']}_{cell.get('alpha', cell.get('target_fraction'))}_{cell.get('critic_entropy', 1.0)}_{length}.json"
    return {"_path": name, "report_schema": 3, "condition": cell["condition"], "platform": platform, "platform_fingerprint": fingerprints[0],
            "args": {"tier": "dev", "sigmas": [0.0], "seeds": list(range(n)), "delay": None, "lam": None, "set": [f"temperature={cell['temperature']}"]},
            "git": {"commit": "c" * 40, "dirty": False, "code_diff_sha256": None}, "evaluation_episode_seeds": [10_000, 10_001],
            "class_structure": {"class_sizes": [8, 5, 4, 2, 1]}, "sac_config": {"oc-sac": cfg, "sac": cfg}, "pairing_defects": [], "runs": runs,
            "baselines": {"0.0": {"uniform": {"expected_failure_rate": [U, U]}, "oracle[replans every quarter]": {"expected_failure_rate": [R, R]}}}}  # fmt: skip


PLANNER = {"args": {"class_sizes": [8, 5, 4, 2, 1], "steps": 200, "random_starts": 4, "planner_seeds": 5},
           "git": {"commit": "c" * 40, "code_diff_sha256": None}, "uniform": U, "planned_failure_rate": [0.31] * 5, "spread_share_of_gain_over_uniform": 0.0}  # fmt: skip


def _design_set(protocol, g_oc=None, g_sac=None, fingerprints=None):
    design = protocol.load_design("2026-11-30")
    flat = [0.80 + 0.001 * (s % 3) for s in range(40)]
    g_oc, g_sac = g_oc or {}, g_sac or {}
    reports = []
    for i, cell in enumerate(design["cells"]):
        platform = "modal-a" if i % 2 == 0 else "modal-b"
        fps = (fingerprints or {}).get(platform, ("A" * 64,) if platform == "modal-a" else ("B" * 64,))
        for length in design["lengths"]:
            reports.append(_report(cell, length, g_oc.get(length, flat), g_sac.get(length, flat), platform, fps))
    probes = [r for r in reports if r["sac_config"]["oc-sac"]["total_quarters"] == 12_000 and r["condition"] == "c-given"
              and r["sac_config"]["oc-sac"]["temperature"] == "fixed" and r["sac_config"]["oc-sac"]["alpha"] in (0.3, 1.0)]  # fmt: skip
    return design, reports, probes


def test_the_2026_11_30_design_converges_at_the_shortest_length_whose_later_steps_all_pass(protocol):
    design, reports, probes = _design_set(protocol)
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "CONVERGED" and result["length"] == 12_000 and result["design"] == "2026-11-30", lines
    assert result["condition"] == "c-given+no-c" and len(result["instances"]) == 38  # 19 cells x 2 agents
    rising = {12_000: [0.3 + 0.001 * (s % 3) for s in range(40)]}  # every seed learns more between 12k and 24k
    design, reports, probes = _design_set(protocol, g_oc=rising, g_sac=rising)
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "CONVERGED" and result["length"] == 24_000
    flipped = {96_000: [0.80 + 0.001 * (s % 3) for s in range(40)]}
    flipped[96_000][0] = 0.1  # one seed stops learning at the longest length
    design, reports, probes = _design_set(protocol, g_oc=flipped)
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "STOP" and result["length"] is None
    assert all(reason == "UNDECIDED" for reason in result["reasons"].values()) and "oc-sac" in next(iter(result["reasons"]))


def test_the_probe_set_platform_rule_and_the_first_window_note(protocol):
    design, reports, probes = _design_set(protocol, fingerprints={"modal-a": ("A" * 64, "C" * 64), "modal-b": ("B" * 64,)})
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "CONVERGED", lines  # two fingerprints inside one workspace are allowed when the probe recorded both
    design, reports, probes = _design_set(protocol)
    reports[5]["runs"][0]["host"]["fingerprint"]["platform_fingerprint"] = "Z" * 64  # a job outside its workspace's probe set
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "DEFECT" and any("outside the probe set" in d for d in result["defects"])
    with pytest.raises(ValueError, match="needs --probe"):
        protocol.step1(_design_set(protocol)[1], PLANNER, design, [])
    design, reports, probes = _design_set(protocol)
    reports[1]["runs"][0]["host"]["fingerprint"]["platform_fingerprint"] = reports[1]["runs"][1]["host"]["fingerprint"]["platform_fingerprint"] = "A" * 63 + "9"
    for run in probes[0]["runs"][2:4]:  # the probe of the same workspace recorded that CPU too (its seed 1 ran there)
        run["host"]["fingerprint"]["platform_fingerprint"] = "A" * 63 + "9"
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "CONVERGED" and any(line.startswith("note (b)") and "fingerprints" in line for line in lines)


def test_the_design_refuses_reports_outside_it(protocol):
    design, reports, probes = _design_set(protocol)
    reports[0]["sac_config"]["oc-sac"]["alpha"] = reports[0]["sac_config"]["sac"]["alpha"] = 0.5
    with pytest.raises(ValueError, match="does not include"):
        protocol.step1(reports, PLANNER, design, probes)
    design, reports, probes = _design_set(protocol)
    reports[0]["args"]["seeds"] = list(range(30))
    with pytest.raises(ValueError, match="dev seeds"):
        protocol.step1(reports, PLANNER, design, probes)
    design, reports, probes = _design_set(protocol)
    with pytest.raises(ValueError, match="exactly one report"):
        protocol.step1(reports[:-1], PLANNER, design, probes)


def test_the_critic_entropy_weight_leaves_the_published_agent_bit_for_bit_and_changes_it_at_zero():
    from ocmdp.agents.oc_sac import SACConfig, parameter_sha256, train

    with pytest.raises(ValueError, match="critic_entropy"):
        SACConfig(critic_entropy=1.5)
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        import train_agent
    finally:
        sys.path.remove(str(EXPERIMENTS))
    tiny = dict(total_quarters=240, learning_starts=48, batch_size=32, hidden_dim=16, dual_update_every=40, entropy="action", temperature="fixed", alpha=0.3)

    def final(**extra):
        return parameter_sha256(train(train_agent.make_env(0.0), SACConfig(**tiny, **extra), seed=0).agent)

    published = final()
    assert final(critic_entropy=1.0) == published  # the default weight is the published target, bit for bit
    assert final(critic_entropy=0.0) != published  # removing the bonus from the critic changes training
    at_zero_temperature = dict(tiny, alpha=0.0)
    assert parameter_sha256(train(train_agent.make_env(0.0), SACConfig(**at_zero_temperature), seed=0).agent) == \
        parameter_sha256(train(train_agent.make_env(0.0), SACConfig(**at_zero_temperature, critic_entropy=0.0), seed=0).agent)  # nothing to remove at alpha 0


def test_a_soft_policy_below_the_majority_passes_above_temperature_0_and_a_failing_configuration_is_flagged(protocol):
    soft = {L: [0.3 + 0.001 * (s % 3) for s in range(40)] for L in (12_000, 24_000, 48_000, 96_000)}  # converged, but every run below g = 0.5

    def with_cells(g_by_cell):
        design, reports, probes = _design_set(protocol)
        for r in reports:
            cfg = r["sac_config"]["oc-sac"]
            label = (cfg["temperature"], cfg["alpha"] if cfg["temperature"] == "fixed" else cfg["target_fraction"], cfg["critic_entropy"], r["condition"])
            if label in g_by_cell:
                g = g_by_cell[label][cfg["total_quarters"]]
                for run in r["runs"]:
                    run["expected_failure_rate"] = [U - g[run["seed"]] * (U - R)] * 2
        return protocol.step1(reports, PLANNER, design, probes)

    lines, result = with_cells({("fixed", 3.0, 1.0, "c-given"): soft})
    assert result["verdict"] == "CONVERGED" and "unqualified" not in result, lines  # no majority clause at temperature 3
    lines, result = with_cells({("fixed", 0.0, 1.0, "c-given"): soft})
    assert result["verdict"] == "STOP" and "reference" in lines[-1]  # at fixed 0 the clause holds, and the reference failing stops the line
    flip = {L: [0.8] * 40 for L in (12_000, 24_000, 48_000)} | {96_000: [0.8] * 39 + [0.1]}
    flip[96_000] = [0.8 - 0.3 * (s < 4) for s in range(40)]  # four seeds stop learning at the longest length: not converged
    lines, result = with_cells({("fixed", 1.0, 1.0, "c-given"): flip})
    assert result["verdict"] == "CONVERGED" and result["unqualified"] == ["c-given fixed 1"], lines
    many = {("fixed", a, 0.0, "c-given"): flip for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)} | {("fixed", 1.0, 1.0, "c-given"): flip}
    lines, result = with_cells(many)
    assert result["verdict"] == "STOP" and "more than 6" in lines[-1]
