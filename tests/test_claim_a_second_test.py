"""Claim A's second held-out test: the candidate lattice, the power gate, the D5 scorer and the sweep's --first-episode.

Every input is synthetic; no file under runs/ is read.
"""

import importlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
GRID = (0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)
DELAYS = (0, 1, 2, 4, 8)
LAMS = (0.0, 0.5, 0.8, 0.95)
LINES = tuple((d, lam) for d in DELAYS for lam in LAMS)
BASE = {"kappa": 0.1, "delta": 0.05, "horizon": 40}
CONTRAST = "planned_once_minus_greedy"


def _module(name: str):
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(EXPERIMENTS))


def _report(curve, kappa=0.1, delta=0.05, lines=LINES, episodes=40, spread=0.003, shared=0.0, seed=5) -> dict:
    """A dev-tier phase report: planned-once minus greedy is curve(delay, lam, sigma) in each cell, plus episode noise.

    Each episode carries a shift common to every cell (sd `shared`) and noise of its own in each cell (sd `spread`).
    """
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0, shared, episodes)
    results = []
    for delay, lam in lines:
        for s in GRID:
            own = rng.normal(0.0, spread, episodes)
            results.append({"delay": delay, "lam": lam, "sigma": s, "policy": "greedy", "expected_failure_rate": [0.4] * episodes})
            results.append({"delay": delay, "lam": lam, "sigma": s, "policy": "planned-once",
                            "expected_failure_rate": (0.4 + curve(delay, lam, s) + common + own).tolist()})  # fmt: skip
    return {"args": {"tier": "dev"}, "instance": {"kappa": kappa, "delta": delta, "horizon_quarters": 40},
            "evaluation_episode_seeds": list(range(10_000, 10_000 + episodes)), "results": results}  # fmt: skip


# ---------------------------------------------------------------- the candidate lattice


def test_the_candidates_are_the_octave_lattice_minus_the_spent_settings_and_their_neighbours():
    from ocmdp.core.selection import check_rates

    lattice = _module("claim_a_candidate_lattice")
    assert lattice.KAPPAS == tuple(0.1 * 2.0**i for i in range(-1, 4))
    assert lattice.DELTAS == tuple(0.05 * 2.0**j for j in range(-2, 3))
    previous = json.loads((EXPERIMENTS / "claim_a_candidate_settings_2026-11-28.json").read_text(encoding="utf-8"))
    first = json.loads((EXPERIMENTS / "claim_a_heldout_settings.json").read_text(encoding="utf-8"))
    seen = [previous["base"], {**previous["base"], "horizon": 20}, {**previous["base"], "horizon": 80}, *first["settings"], *previous["settings"]]
    spent = {(s["kappa"], s["delta"], s["horizon"]) for s in seen}
    assert set(lattice.SPENT) == spent and len(spent) == 11

    def close(a, b):
        return abs(math.log(a / b)) <= math.log(math.sqrt(2)) + 1e-12

    every = [(k, d) for k in lattice.KAPPAS for d in lattice.DELTAS]
    expected = [(k, d) for k, d in every if not any(close(k, sk) and close(d, sd) for sk, sd, _ in spent)]
    got = [(s["kappa"], s["delta"]) for s in lattice.candidates()]
    assert got == expected == sorted(got) and len(got) == 18
    on_lattice = {(k, d) for k, d, _ in spent if (k, d) in every}
    assert len(on_lattice) == 7 and set(got) == set(every) - on_lattice  # the neighbour rule removes nothing more here
    assert all(s["horizon"] == 40 for s in lattice.candidates())
    for k, d in got:
        assert k + d <= 1
        check_rates(k, d)


def test_the_neighbour_rule_needs_both_rates_within_a_factor_sqrt_2_of_a_spent_setting():
    lattice = _module("claim_a_candidate_lattice")
    assert lattice.excluded(0.1, 0.05)  # spent itself
    assert lattice.excluded(0.55, 0.05)  # 1.375 from (0.4, 0.05)
    assert lattice.excluded(0.14, 0.07)  # 1.4 in both rates from (0.1, 0.05)
    assert not lattice.excluded(0.6, 0.05)  # 1.5 from (0.4, 0.05)
    assert not lattice.excluded(0.3, 0.2)  # kappa spent, but delta a factor 2 from every spent delta


def test_the_settings_file_is_the_scripts_output_on_the_2026_11_28_base_lines_and_grid():
    lattice, null = _module("claim_a_candidate_lattice"), _module("null_phase_predictions")
    path = EXPERIMENTS / "claim_a_candidate_settings_2026-11-29.json"
    text = path.read_text(encoding="utf-8")
    assert text == json.dumps(lattice.spec(), indent=1) + "\n"
    spec = json.loads(text)
    previous = json.loads((EXPERIMENTS / "claim_a_candidate_settings_2026-11-28.json").read_text(encoding="utf-8"))
    assert list(spec) == list(previous)
    assert all(spec[k] == previous[k] for k in ("base", "class_sizes", "delays", "lams", "sigmas"))
    assert "before any theory prediction or gate count" in spec["fixed"]
    assert len(null.load_settings(path)) == 18 == _module("claim_a2_score").CANDIDATES


# ---------------------------------------------------------------- the power gate


def test_placements_follow_the_scorers_crossing_and_censoring_rule():
    power, scorer = _module("claim_a_power"), _module("score_phase_predictions")
    grid = np.array(GRID)
    rng = np.random.default_rng(2)
    rows = rng.normal(size=(3000, len(GRID)))
    rows[rng.random(rows.shape) < 0.25] = 0.0
    rows[:200], rows[200:400], rows[400:450] = np.abs(rows[:200]), -np.abs(rows[200:400]), 0.0
    rows[450] = [0.1, -0.1, 0.0, 0.0, 0.2, 0.1, 0.3]  # exact zeros inside the change of sign
    for beyond in (1, -1):
        placed = power.placements(grid, rows, beyond)
        for prediction in ((None, 1), (None, -1), (0.07, 1), (0.9, -1), (0.01, 1)):
            mine = np.abs(np.log(placed / power.placed_prediction(grid, prediction, beyond)))
            theirs = [scorer.line_error(grid, scorer.crossing(grid, row, beyond), prediction, beyond) for row in rows]
            np.testing.assert_allclose(mine, theirs, rtol=0, atol=1e-12)
    assert power.placements(grid, rows.reshape(10, 300, len(GRID)), 1).shape == (10, 300)


def test_the_simulation_scores_a_data_set_as_the_pinned_scorer_does():
    power, a2 = _module("claim_a_power"), _module("claim_a2_score")
    grid, n, resamples = np.array(GRID), 30, 200
    rng = np.random.default_rng(11)
    keys = [(0.4, 0.2, 40, d, 0.5) for d in DELAYS]
    values = (grid - 0.15)[None, :, None] * rng.uniform(0.5, 2.0, (len(keys), 1, 1)) + rng.normal(0.0, 0.02, (len(keys), len(GRID), n))
    values[0, :3] = 0.0
    theory = {k: (0.2, 1) for k in keys} | {keys[2]: (0.01, 1)}
    null = {k: (None, 1) for k in keys} | {keys[1]: (None, -1)}
    lines = {k: (grid, values[i]) for i, k in enumerate(keys)}
    want_e, want_null = a2.bootstrap(lines, n, theory, null, 1, resamples, 0)
    placed = [np.array([power.placed_prediction(grid, p[k], 1) for k in keys]) for p in (theory, null)]
    got_e, got_null = power.resampled_errors(values, power.resample_counts(n, resamples, 0), grid, *placed, 1)
    np.testing.assert_allclose(got_e, want_e, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(got_null, want_null, rtol=1e-12, atol=1e-15)


def _null(base_map: dict, settings: list[tuple]) -> dict:
    rows = _module("null_phase_predictions").null_predictions(base_map, CONTRAST, 1, [dict(zip(("kappa", "delta", "horizon"), s)) for s in settings])
    return {(r["kappa"], r["delta"], r["horizon"], r["delay"], r["lam"]): (r["sigma_star"], r["sign_at_max_sigma"]) for r in rows["lines"]}


def test_power_is_high_when_the_theory_is_the_truth():
    power, scorer = _module("claim_a_power"), _module("score_phase_predictions")
    grid = np.array(GRID)
    base_map = _report(lambda d, lam, s: 0.01 + s)  # positive at every sigma: the null carries "crossed below the grid"
    setting = (0.4, 0.2, 40)
    truth = {(*setting, *line): grid - 0.33 for line in LINES}
    theory = {k: scorer.crossing(grid, curve, 1) for k, curve in truth.items()}
    arrays = power.world([setting], truth, power.base_cells(base_map, grid), theory, _null(base_map, [setting]), grid, 1)
    out = power.simulate(*arrays, grid, 1, 200, 100, 500, 0)
    assert out["datasets"] == 100 and out["passes"] >= 95


def test_with_the_null_true_the_false_pass_share_is_near_the_level():
    power = _module("claim_a_power")
    grid, datasets = np.array(GRID), 400
    # every line crosses inside the grid, and each episode shifts every cell alike, so the lines' errors move together
    base_map = _report(lambda d, lam, s: s - 0.15, spread=0.003, shared=0.03)
    setting = (0.4, 0.2, 40)
    base, null = power.base_cells(base_map, grid), _null(base_map, [setting])
    truth = {(*setting, *line): base[line][0] for line in LINES}
    # the least favourable theory: a hair's breadth from the null, which is right by construction
    theory = {k: (sigma_star * 1.001, sign) for k, (sigma_star, sign) in null.items()}
    out = power.simulate(*power.world([setting], truth, base, theory, null, grid, 1), grid, 1, 200, datasets, 1000, 0)
    level = power.FALSE_PASS
    assert abs(out["passes"] / datasets - level) <= 3 * math.sqrt(level * (1 - level) / datasets)
    assert set(out) == {"datasets", "passes"}  # the struck E_null coverage clause is not computed
    tie = power.simulate(*power.world([setting], truth, base, null, null, grid, 1), grid, 1, 200, 50, 200, 0)
    assert tie["passes"] == 0  # the null scored as the theory ties with itself and fails


def _gate_files(tmp_path: Path, base_curve, settings: list[tuple[dict, object]]) -> list[str]:
    """Predictions, stage-3 table, base map and settings file; each setting's stage-3 curve is curve(delay, lam) on GRID."""
    scorer = _module("score_phase_predictions")
    grid = np.array(GRID)
    table, lines = [], []
    for setting, curve in settings:
        for delay, lam in LINES:
            c = curve(delay, lam)
            sigma_star, sign = scorer.crossing(grid, c, 1)
            table.append({**setting, "delay": delay, "lam": lam, "C": c.tolist()})
            lines.append({**setting, "delay": delay, "lam": lam, "sigma_star": sigma_star, "sign_at_max_sigma": sign})
    contents = {
        "predictions": {"contrast": CONTRAST, "sign_beyond_crossing": 1, "lines": lines},
        "table": table,
        "base": _report(lambda d, lam, s: base_curve(s)),
        "settings": {"base": BASE, "settings": [s for s, _ in settings], "delays": list(DELAYS), "lams": list(LAMS), "sigmas": list(GRID)},
    }
    for name, content in contents.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    return [str(tmp_path / f"{name}.json") for name in contents]


def _gate(monkeypatch, capsys, argv: list[str]) -> tuple[int, list[str]]:
    power = _module("claim_a_power")
    monkeypatch.setattr(power, "DATASETS", 40)
    monkeypatch.setattr(power, "RESAMPLES", 200)
    monkeypatch.setattr(sys, "argv", ["claim_a_power.py", *argv])
    code = power.main()
    return code, capsys.readouterr().out.splitlines()


A = {"kappa": 0.4, "delta": 0.2, "horizon": 40}
B = {"kappa": 0.05, "delta": 0.0125, "horizon": 40}
C = {"kappa": 0.8, "delta": 0.1, "horizon": 40}
FAR = np.array(GRID) - 0.33  # crosses at 0.33, far from every null crossing below


def test_the_gate_ranks_by_power_then_count_then_order_and_prints_no_crossing(tmp_path, monkeypatch, capsys):
    near = 0.01 + np.array(GRID)  # the base map's own curve: the theory agrees with the null on that line
    settings = [(B, lambda d, lam: near if d == 8 else FAR), (C, lambda d, lam: near), (A, lambda d, lam: FAR)]
    code, out = _gate(monkeypatch, capsys, _gate_files(tmp_path, lambda s: 0.01 + s, settings))
    every = "(Monte Carlo SE 0.0000; 40 of 40 data sets)"
    assert out == [
        "kappa 0.05, delta 0.0125, horizon 40: 16 of 20 lines discriminating",
        "kappa 0.8, delta 0.1, horizon 40: 0 of 20 lines discriminating",
        "kappa 0.4, delta 0.2, horizon 40: 20 of 20 lines discriminating",
        f"kappa 0.05, delta 0.0125, horizon 40: pass probability 1.0000 {every}",
        f"kappa 0.4, delta 0.2, horizon 40: pass probability 1.0000 {every}",
        f"family [[0.4, 0.2, 40], [0.05, 0.0125, 40]]: joint pass probability 1.0000 {every}",  # tied in power, so by count
        "null true: false-pass share 0.0000 (Monte Carlo SE 0.0000; 0 of 40 data sets)",
        "FAMILY LAUNCHES: family [[0.4, 0.2, 40], [0.05, 0.0125, 40]], needing joint power at least 0.8 and a "
        "false-pass share at most 0.0125 plus two Monte Carlo standard errors at that level, 0.0476",  # 0.0125 + 2 sqrt(0.0125 x 0.9875 / 40)
    ]
    assert code == 0 and "0.33" not in "\n".join(out)


def test_the_gate_stops_with_fewer_than_two_eligible_settings_or_a_failed_calibration(tmp_path, monkeypatch, capsys):
    near = 0.01 + np.array(GRID)
    one = tmp_path / "one"
    one.mkdir()
    code, out = _gate(monkeypatch, capsys, _gate_files(one, lambda s: 0.01 + s, [(A, lambda d, lam: FAR), (C, lambda d, lam: near)]))
    assert code == 1 and out[-1] == "NO TEST: 1 setting(s) with at least 15 of 20 lines discriminating, 2 needed"
    assert not any("probability" in line for line in out)
    # every base line crosses inside the grid: the struck E_null coverage clause failed such a family by construction
    inside = tmp_path / "inside"
    inside.mkdir()
    files = _gate_files(inside, lambda s: s - 0.15, [(A, lambda d, lam: FAR), (B, lambda d, lam: FAR)])
    code, out = _gate(monkeypatch, capsys, files)
    assert code == 0 and "joint pass probability 1.0000" in out[-3] and out[-2].startswith("null true: false-pass share 0.0000")
    assert out[-1].startswith("FAMILY LAUNCHES") and not any("coverage" in line for line in out)
    power, real = _module("claim_a_power"), _module("claim_a_power").simulate

    def rigged(false_passes):  # the true simulation, with the null-true world's pass count set; only that world's curves are not FAR
        def simulate(curves, *rest):
            out = real(curves, *rest)
            return out if np.allclose(curves, FAR) else out | {"passes": false_passes}
        return simulate

    for false_passes, launched in ((1, True), (2, False)):  # 1 and 2 of 40 against the limit 0.0476
        monkeypatch.setattr(power, "simulate", rigged(false_passes))
        code, out = _gate(monkeypatch, capsys, files)
        assert (code == 0) is launched and out[-2].startswith(f"null true: false-pass share {false_passes / 40:.4f}")
        assert out[-1].startswith("FAMILY LAUNCHES" if launched else "NO TEST: family")


def test_the_amended_calibration_is_a_false_pass_share_at_most_the_level_plus_two_monte_carlo_errors_there():
    power = _module("claim_a_power")
    assert not hasattr(power, "COVERAGE") and power.FALSE_PASS == 0.0125
    assert power.false_pass_limit(400) == pytest.approx(0.0125 + 2 * math.sqrt(0.0125 * 0.9875 / 400))  # 0.02361
    powered = {"passes": 320, "datasets": 400}
    assert power.launches(powered, {"passes": 9, "datasets": 400})  # 0.0225
    assert not power.launches(powered, {"passes": 10, "datasets": 400})  # 0.025
    assert not power.launches({"passes": 319, "datasets": 400}, {"passes": 0, "datasets": 400})  # power below 0.80


# ---------------------------------------------------------------- the D5 scorer

FIELDS_95 = ("E", "E_ci95", "margin", "verdict", "E_null", "E_minus_E_null_ci95", "verdict_vs_null")


@pytest.mark.parametrize("left_out", [0, 30])
def test_the_d5_scorers_95_fields_are_the_pinned_scorers_bit_for_bit(left_out):
    a2, scorer = _module("claim_a2_score"), _module("score_phase_predictions")
    reports = [_report(lambda d, lam, s: s - 0.1 - 0.02 * d, kappa=0.2, episodes=15, spread=0.02, seed=1),
               _report(lambda d, lam, s: s - 0.2 + 0.1 * lam, kappa=0.4, episodes=15, spread=0.02, shared=0.01, seed=2)]  # fmt: skip
    lines, episodes = scorer.measured_lines(reports, CONTRAST)
    keys = sorted(lines)
    theory = {k: (0.12 + 0.01 * k[3], 1) for k in keys[left_out:]}  # leaving 30 of 40 out makes E infinite
    null = {k: (0.15, 1) for k in keys}
    mine = a2.score(lines, episodes, theory, null, 1, resamples=300, seed=0)
    pinned = scorer.score(lines, episodes, theory, null, [], 1, math.log(math.sqrt(2)), 300, 0)
    assert json.dumps({k: mine[k] for k in FIELDS_95}) == json.dumps({k: pinned[k] for k in FIELDS_95})
    (d_low, d_high), (low, high) = mine["D_interval"], mine["E_minus_E_null_ci95"]
    assert d_low <= low and high <= d_high
    assert mine["D_percentiles"] == [1.25, 98.75] and mine["verdict_d5"] == a2.verdict(mine["D_interval"])


def test_the_d5_verdict_and_the_joint_reading():
    a2 = _module("claim_a2_score")
    assert a2.PERCENTILES == pytest.approx([100 * a2.ALPHA, 100 * (1 - a2.ALPHA)]) and a2.ALPHA == 0.025 / 2
    assert a2.verdict([-0.3, -0.01]) == "pass"
    assert a2.verdict([0.0, 0.2]) == "fail" and a2.verdict([0.0, 0.0]) == "fail"  # a tie with the null fails
    assert a2.verdict([-0.1, 0.0]) == "inconclusive"
    chosen = " The second family was chosen from 18 candidate settings for theory-null disagreement."
    assert a2.sentence("pass") == "The second of two preregistered held-out tests passed; the first was inconclusive." + chosen
    assert a2.sentence("fail") == "Refuted at the second family." + chosen
    assert a2.sentence("inconclusive") == "Not upheld in two preregistered tests." + chosen


def test_the_null_scored_as_the_theory_fails_the_d5_rule():
    a2, scorer = _module("claim_a2_score"), _module("score_phase_predictions")
    lines, episodes = scorer.measured_lines([_report(lambda d, lam, s: s - 0.15, kappa=0.4, episodes=10, spread=0.02)], CONTRAST)
    null = {k: (0.12, 1) for k in lines}
    out = a2.score(lines, episodes, null, null, 1, resamples=100)
    assert out["D_interval"] == [0.0, 0.0] and out["verdict_d5"] == "fail" and out["sentence"].startswith("Refuted at the second family.")


def test_the_d5_scorer_cli_passes_a_theory_that_places_the_crossing_and_needs_the_null(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps(_report(lambda d, lam, s: s - 0.3, kappa=0.4, delta=0.2, lines=((1, 0.8),), episodes=10, spread=0.001)), encoding="utf-8")
    for name, crossing in (("theory", 0.3), ("null", 0.05)):
        row = {"kappa": 0.4, "delta": 0.2, "horizon": 40, "delay": 1, "lam": 0.8, "sigma_star": crossing, "sign_at_max_sigma": 1}
        (tmp_path / f"{name}.json").write_text(json.dumps({"contrast": CONTRAST, "sign_beyond_crossing": 1, "lines": [row]}), encoding="utf-8")
    command = [sys.executable, "experiments/claim_a2_score.py", str(tmp_path / "theory.json"), str(report)]
    done = subprocess.run([*command, "--null", str(tmp_path / "null.json")], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out["verdict_d5"] == "pass" and out["resamples"] == 10_000 and out["seed"] == 0
    assert out["sentence"].startswith("The second of two preregistered held-out tests passed")
    refused = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert refused.returncode == 2 and "--null" in refused.stderr


# ---------------------------------------------------------------- the sweep's --first-episode


def _sweep(out: Path, *extra: str, script: str = "experiments/sweep_phase_offset.py") -> tuple[dict, dict]:
    done = subprocess.run([sys.executable, script, "--tier", "dev", "--delays", "0", "--lams", "0.5",
                           "--sigmas", "0.1", "--horizon", "4", "--episodes", "2", "--workers", "1", *extra, "--out", str(out)],
                          cwd=ROOT, capture_output=True, text=True, timeout=600)  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    (report,) = out.glob("phase_*.json")
    (record,) = (out / "launches").glob("*.json")
    return json.loads(report.read_text(encoding="utf-8")), json.loads(record.read_text(encoding="utf-8"))


def test_the_pinned_sweep_is_byte_identical_to_the_version_the_first_test_pins():
    """The first test's preregistrations pin experiments/sweep_phase_diagram.py by SHA-256; the offset lives in a wrapper."""
    import hashlib

    digest = hashlib.sha256((ROOT / "experiments" / "sweep_phase_diagram.py").read_bytes()).hexdigest()
    assert digest == "5d964989fe715cc63ed30ea4a5bc22775e5c2fa093c1b826db41f497ac423bb8"


def test_the_offset_sweep_defaults_to_the_tiers_first_seed_and_shifts_by_first_episode(tmp_path):
    from ocmdp.eval.seeds import eval_seed

    plain, plain_record = _sweep(tmp_path / "plain", script="experiments/sweep_phase_diagram.py")
    default, record = _sweep(tmp_path / "default")
    assert default["evaluation_episode_seeds"] == plain["evaluation_episode_seeds"] == [eval_seed(0), eval_seed(1)]  # dev's start, 0
    def own(args: dict) -> dict:  # the sweep's own arguments, apart from the output directory each run is given
        return {k: v for k, v in args.items() if k != "out"}

    assert own(default["args"]) == own(plain["args"]) and own(record["args"]) == own(plain_record["args"])
    assert [r["expected_failure_rate"] for r in default["results"]] == [r["expected_failure_rate"] for r in plain["results"]]
    shifted, _ = _sweep(tmp_path / "shifted", "--first-episode", "1")
    assert shifted["evaluation_episode_seeds"] == [eval_seed(1), eval_seed(2)]
    rates = {r["policy"]: r["expected_failure_rate"] for r in default["results"]}
    assert all(rates[r["policy"]][1] == r["expected_failure_rate"][0] for r in shifted["results"])  # one seed, one episode


@pytest.mark.parametrize("first", ["-1", "99", "100"])
def test_the_offset_sweep_refuses_a_first_episode_that_leaves_the_tier(first, tmp_path):
    done = subprocess.run([sys.executable, "experiments/sweep_phase_offset.py", "--tier", "dev", "--episodes", "2", "--first-episode", first,
                           "--out", str(tmp_path)], cwd=ROOT, capture_output=True, text=True, timeout=300)  # fmt: skip
    assert done.returncode == 2 and "--first-episode" in done.stderr and "[0, 99]" in done.stderr
    assert not list(tmp_path.iterdir())
