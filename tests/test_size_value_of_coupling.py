"""experiments/size_value_of_coupling.py on a synthetic ablation report: pairing, margin, power and the count rule."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import size_value_of_coupling as size  # noqa: E402

CELLS = ((0.8, 1), (0.9, 3), (0.0, 0))


def report(gap: float, spread: float, seeds: int = 10, episodes: int = 10, diverged: int | None = None) -> dict:
    rng = np.random.default_rng(0)
    runs = []
    for lam, delay in CELLS:
        for variant in size.AGENTS:
            for seed in range(seeds):
                base = 0.14 + 0.01 * rng.standard_normal(episodes)
                shift = (gap if (lam, delay) != (0.0, 0) else 0.0) + spread * rng.standard_normal()
                for view, rates in (("full", base), ("plain-mdp", base + shift)):
                    run = {"variant": variant, "view": view, "lam": lam, "delay": delay, "sigma": 0.0, "seed": seed,
                           "expected_failure_rate": list(rates)}  # fmt: skip
                    if diverged == seed and view == "plain-mdp":
                        run = {**run, "diverged": "nan"}
                    runs.append(run)
    references = {size.cell_key(c): {"uniform": {"expected_failure_rate": [0.25] * episodes},
                                      size.REPLANNER: {"expected_failure_rate": [0.13] * episodes}} for c in CELLS}  # fmt: skip
    return {"runs": runs, "baselines": {"0.0": references}, "args": {"quarters": 12_000}, "tier": "dev"}


def test_the_gap_pairs_views_by_seed_and_drops_a_diverged_pair():
    r = report(0.03, 0.0, diverged=3)
    d, seeds = size.gap_array(r, "sac", (0.8, 1), 0.0)
    assert seeds == [0, 1, 2, 4, 5, 6, 7, 8, 9] and d.shape == (9, 10)
    assert np.allclose(d, 0.03)


def test_the_margin_is_five_percent_of_the_replanners_gain():
    assert abs(size.margin(report(0.03, 0.0), (0.8, 1), 0.0) - 0.05 * 0.12) < 1e-12


def test_power_beyond_the_margin_rises_with_seeds_and_needs_an_effect():
    va, vb, ve = 1e-4, 1e-6, 1e-5
    low = size.power_beyond_margin(0.01, va, vb, ve, 10, 20)
    high = size.power_beyond_margin(0.01, va, vb, ve, 40, 20)
    assert 0.0 < low < high <= 1.0
    assert size.seeds_needed(0.0, va, vb, ve, 20) is None
    n = size.seeds_needed(0.01, va, vb, ve, 20)
    assert size.power_beyond_margin(0.01, va, vb, ve, n, 20) >= size.POWER > size.power_beyond_margin(0.01, va, vb, ve, n - 1, 20)


def test_the_count_rule_floors_rounds_and_caps():
    def block(needs):
        rows = [{"sigma": 0.0, "agent": "sac", "cell": f"c{k}", "seeds_needed_at_design": {str(size.DESIGN_EPISODES): need}}
                for k, need in enumerate(needs)]  # fmt: skip
        return [{"file": "r.json", "rows": rows}]

    assert size.count_rule(block([3, 8]))["N"] == size.FLOOR
    assert size.count_rule(block([8, 35]))["N"] == 40
    capped = size.count_rule(block([8, 114]))
    assert capped["N"] == size.CAP and capped["underpowered_at_cap"] == ["r.json sac c1"]
    assert size.count_rule(block([8, None]))["N"] == size.CAP


def test_a_whole_report_sizes_every_agent_and_cell(tmp_path):
    import json

    path = tmp_path / "ablation.json"
    path.write_text(json.dumps(report(0.03, 0.005)), encoding="utf-8")
    sized = size.size_report(path)
    rows = {(r["agent"], r["cell"]) for r in sized["rows"]}
    assert rows == {(a, size.cell_key(c)) for a in size.AGENTS for c in CELLS}
    control = next(r for r in sized["rows"] if r["cell"] == size.cell_key((0.0, 0)))
    assert "control_equivalence_power" in control and "seeds_needed_at_design" not in control
