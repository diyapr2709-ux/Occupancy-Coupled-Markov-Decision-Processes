"""Score A-acc by its rule: the blind closure must beat every rule comparator, paired per line, one-sided at 0.025.

    python experiments/claim_a_acc_score.py population theory.json --settings settings.json \\
        --comparator gain_x0.75=v1.json --comparator gain_x1.25=v2.json --comparator N1=n1.json --comparator N2=n2.json \\
        --reported no_fold=v3.json --reported N0=carry_over.json
    python experiments/claim_a_acc_score.py score theory.json runs/phase/<report>.json ... --settings settings.json \\
        --comparator <the same four> --reported <the same two>

The rule (pending/2026-11-30-claim-a-next-test-design.md, E1 and E3). Every predictor is a predictions file in
experiments/score_phase_predictions.py's format, placed on the settings file's grid by that scorer's rule (censored to
[smallest positive sigma, largest sigma]). The primary population is the lines on which the theory and all four rule
comparators place the crossing strictly inside that range; it depends on predictions only, so `population` prints it,
with its content hash, before any measurement exists. A measured crossing censored on a population line still scores.
For each comparator c, D_c is the median over the population of e_theory - e_c, where e is |log(sigma_hat / sigma_pred)|
on the scorer's placement, the same measured placement for both, and the interval is a percentile bootstrap over the
shared episodes drawn as claim_a2_score.draws draws them (10 000 resamples, seed 0). The theory passes if the 97.5th
percentile of every D_c is below 0: an intersection-union test, each comparison at the full level 0.025. Any comparator
not beaten fails the test, so a theory identical to one comparator (D_c identically 0) fails. Which comparators were not
beaten names the failure mode: gain_x0.75 or gain_x1.25, the closure's noise gain is not identified to within 25%; N1 or
N2, the closure adds nothing over the noise-free gap and a generic noise law. The rule comparators are the two gain
variants and the two kappa-aware nulls of pending/2026-11-30-claim-a-next-test-design.md. Its third variant, no-fold, is
a `--reported` predictor: on interior lines its crossing lies within a few percent of the theory's (claim_a_acc_power.py
prints each comparator's median |log ratio| to the theory), below what the test resolves, so with the theory true D_no_fold
sits at 0 and the tie clause would fail the theory by construction (decisions/2026-12-05-claim-a-acc.md). `--reported`
predictors (no_fold and the carry-over null N0) get the same fields but enter no verdict. The secondary quantities are
descriptive: each predictor's median error E on the population, the theory's E against the quarter-octave margin
log(2) / 4, and the counts of measured crossings censored below, inside and above.

Per-line errors are computed with claim_a_power.placements and placed_prediction, which tests hold equal to
score_phase_predictions.crossing and line_error on every resample.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from claim_a2_score import draws
from claim_a_acc_grid import SECONDARY_MARGIN
from claim_a_gate import content_hash
from claim_a_power import placed_prediction, placements, resample_counts
from null_phase_predictions import load_settings
from score_phase_predictions import _percentiles, load_predictions, measured_lines

ALPHA = 0.025  # one-sided, for every comparison of the intersection-union rule
UPPER = 100.0 * (1.0 - ALPHA)
RESAMPLES = 10_000
SEED = 0
RULE = ("gain_x0.75", "gain_x1.25", "N1", "N2")
FAILURE_MODES = {
    "gain_x0.75": "the closure's noise gain is not identified to within 25% at these settings",
    "gain_x1.25": "the closure's noise gain is not identified to within 25% at these settings",
    "N1": "the closure adds nothing over the noise-free gap and a generic noise law",
    "N2": "the closure adds nothing over the noise-free gap and a generic noise law",
}
KEY = ("kappa", "delta", "horizon", "delay", "lam")


def interior(grid: np.ndarray, prediction: tuple[float | None, int], beyond: int) -> bool:
    """Whether a prediction is placed strictly inside (smallest positive sigma, largest sigma)."""
    low, high = float(grid[grid > 0].min()), float(grid.max())
    return low < placed_prediction(grid, prediction, beyond) < high


def population(grid: np.ndarray, predictors: dict[str, dict[tuple, tuple]], beyond: int) -> list[tuple]:
    """The lines every predictor predicts and places strictly inside the grid, sorted by key."""
    common = set.intersection(*(set(p) for p in predictors.values()))
    return sorted(k for k in common if all(interior(grid, p[k], beyond) for p in predictors.values()))


def paired_d(e_theory: np.ndarray, e_other: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Median over the population (mask over lines) of e_theory - e_other; (lines, resamples) in, (resamples,) out."""
    return np.median(e_theory[mask] - e_other[mask], axis=0)


def errors(placed_measured: np.ndarray, placed_predicted: np.ndarray) -> np.ndarray:
    """|log(sigma_hat / sigma_pred)| for measured placements (lines, ...) against predicted placements (lines,)."""
    return np.abs(np.log(placed_measured / placed_predicted.reshape(-1, *([1] * (placed_measured.ndim - 1)))))


def comparison(d_point: float, d_boot: np.ndarray) -> dict:
    """One comparator's fields: the point D, its 95% interval, the one-sided bound and whether it is beaten."""
    lo, hi = _percentiles(d_boot, [2.5, 97.5])
    upper = _percentiles(d_boot, [UPPER])[0]
    beaten = upper < 0
    return {"D": d_point, "D_ci95": [lo, hi], "D_upper_one_sided": upper, "beaten": beaten,
            "status": "beaten" if beaten else "lost" if _percentiles(d_boot, [100.0 * ALPHA])[0] >= 0 else "inconclusive"}  # fmt: skip


def verdict(comparisons: dict[str, dict]) -> tuple[str, list[str]]:
    """pass if every rule comparator is beaten; otherwise fail with the failure modes of those not beaten, deduplicated in RULE order."""
    not_beaten = [name for name in RULE if not comparisons[name]["beaten"]]
    modes = []
    for name in not_beaten:
        if FAILURE_MODES[name] not in modes:
            modes.append(FAILURE_MODES[name])
    return ("pass" if not not_beaten else "fail"), modes


def score(lines: dict, episodes: int, grid: np.ndarray, theory: dict, comparators: dict[str, dict], reported: dict[str, dict],
          beyond: int, resamples: int = RESAMPLES, seed: int = SEED) -> dict:  # fmt: skip
    """The full A-acc scoring of measured lines against the theory, the rule comparators and the reported predictors."""
    pop = population(grid, {"theory": theory, **comparators}, beyond)
    if not pop:
        raise ValueError("the population is empty: no line is placed inside the grid by the theory and every comparator")
    keys = sorted(lines)
    mask = np.array([k in set(pop) for k in keys])
    for key in keys:
        if not (grid.shape == lines[key][0].shape and np.array_equal(grid, lines[key][0])):
            raise ValueError(f"line {key} is measured on {lines[key][0].tolist()}, not the settings grid {grid.tolist()}")
    values = np.stack([lines[k][1] for k in keys])  # (lines, sigmas, episodes)
    counts = resample_counts(episodes, resamples, seed)
    means = (values.reshape(len(keys) * len(grid), episodes) @ counts.T / episodes).reshape(len(keys), len(grid), -1).transpose(0, 2, 1)
    placed_boot = placements(grid, means, beyond)  # (lines, resamples)
    placed_point = placements(grid, values.mean(axis=2), beyond)  # (lines,)
    predicted = {name: np.array([placed_prediction(grid, p[k], beyond) if k in p else math.nan for k in keys])
                 for name, p in {"theory": theory, **comparators, **reported}.items()}  # fmt: skip
    e_boot = {name: errors(placed_boot, pred) for name, pred in predicted.items()}
    e_point = {name: errors(placed_point, pred) for name, pred in predicted.items()}
    comparisons = {name: comparison(float(paired_d(e_point["theory"], e_point[name], mask)), paired_d(e_boot["theory"], e_boot[name], mask))
                   for name in list(comparators) + list(reported)}  # fmt: skip
    outcome, modes = verdict(comparisons)
    low, high = float(grid[grid > 0].min()), float(grid.max())
    e_theory_point = float(np.median(e_point["theory"][mask]))
    return {
        "population": [dict(zip(KEY, k)) for k in pop],
        "population_sha256": content_hash([list(k) for k in pop]),
        "population_size": len(pop),
        "lines_measured": len(keys),
        "comparators": {name: comparisons[name] for name in comparators},
        "verdict": outcome,
        "failure_modes": modes,
        "reported": {name: comparisons[name] for name in reported},
        "E": {name: float(np.median(e_point[name][mask])) for name in e_point},
        "E_theory_ci95": _percentiles(np.median(e_boot["theory"][mask], axis=0), [2.5, 97.5]),
        "secondary_margin": SECONDARY_MARGIN,
        "E_theory_within_margin": e_theory_point < SECONDARY_MARGIN,
        "censoring_measured_on_population": {"below": int((placed_point[mask] <= low).sum()), "inside": int(((placed_point[mask] > low) & (placed_point[mask] < high)).sum()),
                                             "above": int((placed_point[mask] >= high).sum())},  # fmt: skip
        "alpha_one_sided": ALPHA,
        "resamples": resamples,
        "seed": seed,
        "rule": "pass only if the one-sided upper bound of D_c is below 0 for every rule comparator; a tie fails",
    }


def _parse_predictors(items: list[str], required: tuple[str, ...] | None) -> dict[str, Path]:
    out = {}
    for item in items:
        name, _, path = item.partition("=")
        if not path or name in out:
            raise ValueError(f"predictor arguments are name=path, each name once; got {item!r}")
        out[name] = Path(path)
    if required is not None and tuple(sorted(out)) != tuple(sorted(required)):
        raise ValueError(f"the rule comparators are exactly {list(required)}; got {sorted(out)}")
    return out


def _grid(settings: Path) -> np.ndarray:
    spec = json.loads(settings.read_text(encoding="utf-8"))
    grid = np.asarray(sorted(spec["sigmas"]), dtype=float)
    if grid[0] != 0.0 or len(grid) < 3 or len(set(grid.tolist())) != len(grid):
        raise ValueError("the settings file's sigmas must be distinct, start at 0 and hold at least two positive values")
    return grid


def _predictions_only(path: Path) -> tuple[str, int, dict]:
    """A predictions file read without a report: contrast, sign and {key: (sigma_star, sign_at_max_sigma)}."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for row in spec["lines"]:
        if row["sign_at_max_sigma"] not in (1, -1):
            raise ValueError(f"sign_at_max_sigma must be 1 or -1 in {path}")
        rows[tuple(row[k] for k in KEY)] = (row["sigma_star"], row["sign_at_max_sigma"])
    return spec["contrast"], spec["sign_beyond_crossing"], rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("population", "score"))
    parser.add_argument("theory", type=Path)
    parser.add_argument("reports", type=Path, nargs="*", help="score only: runs/phase reports, one per setting, sharing their episodes")
    parser.add_argument("--settings", type=Path, required=True, help="the settings file whose sigmas are the grid")
    parser.add_argument("--comparator", action="append", default=[], help="name=path for each of " + ", ".join(RULE))
    parser.add_argument("--reported", action="append", default=[], help="name=path for predictors reported beside the rule, such as N0")
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        grid = _grid(args.settings)
        comparator_paths = _parse_predictors(args.comparator, RULE)
        reported_paths = _parse_predictors(args.reported, None)
        if args.command == "population":
            if args.reports:
                raise ValueError("population takes no reports")
            contrast, beyond, theory = _predictions_only(args.theory)
            comparators = {}
            for name, path in comparator_paths.items():
                other_contrast, other_beyond, comparators[name] = _predictions_only(path)
                if (other_contrast, other_beyond) != (contrast, beyond):
                    raise ValueError(f"{name} predicts {other_contrast!r} with sign {other_beyond}, not {contrast!r} with sign {beyond}")
            pop = population(grid, {"theory": theory, **comparators}, beyond)
            out = {"population": [dict(zip(KEY, k)) for k in pop], "population_sha256": content_hash([list(k) for k in pop]),
                   "population_size": len(pop), "lines_predicted_by_theory": len(theory), "grid": grid.tolist(),
                   "interior_by_predictor": {name: sum(interior(grid, v, beyond) for v in p.values()) for name, p in {"theory": theory, **comparators}.items()}}  # fmt: skip
            print(json.dumps(out, indent=2))
            return 0
        if not args.reports:
            raise ValueError("score needs at least one report")
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.reports]
        contrast = json.loads(args.theory.read_text(encoding="utf-8"))["contrast"]
        lines, episodes = measured_lines(reports, contrast)
        _, beyond, theory, _ = load_predictions(args.theory, lines)
        loaded = {}
        for name, path in {**comparator_paths, **reported_paths}.items():
            other_contrast, other_beyond, loaded[name], _ = load_predictions(path, lines)
            if (other_contrast, other_beyond) != (contrast, beyond):
                raise ValueError(f"{name} predicts {other_contrast!r} with sign {other_beyond}, not {contrast!r} with sign {beyond}")
        result = score(lines, episodes, grid, theory, {n: loaded[n] for n in comparator_paths}, {n: loaded[n] for n in reported_paths},
                       beyond, args.resamples, args.seed)  # fmt: skip
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    result.update(contrast=contrast, reports=[str(p) for p in args.reports], theory=str(args.theory),
                  comparator_files={n: str(p) for n, p in comparator_paths.items()}, reported_files={n: str(p) for n, p in reported_paths.items()})  # fmt: skip
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
