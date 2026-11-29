"""The power gate that chooses Claim A's second held-out family. Prints probabilities, Monte Carlo errors and counts, never a crossing or a map value.

    python experiments/claim_a_power.py <predictions.json> <stage3_table.json> runs/phase/<base map>.json \\
        experiments/claim_a_candidate_settings_2026-11-29.json

The rule (arena/2026-11-29-claim-a-second-test-outcome.md, D2, as amended by arena/2026-11-29-claim-a-second-test-amendment.md):
  (a) a candidate setting is eligible if claim_a_family_gate.discriminating_counts, unchanged, finds at least 15 of its
      20 lines on which the theory and the theory-free null differ by more than log sqrt 2;
  (b) each eligible setting's pass probability under the theory is simulated at n = 200 episodes per cell, and the family
      is the two most probable, ties by count, then by the settings file's order;
  (c) the family launches only if its joint 40-line simulated pass probability is at least 0.80 and, with the null true,
      its false-pass share is at most 0.0125 plus two Monte Carlo standard errors (false_pass_limit).
Fewer than two eligible settings, or a failed (c), means no test. Exit code 0 when the family launches, 1 otherwise.
The amendment struck (c)'s clause "E_null coverage at least 0.95 when the null is true": E_null's true value is then 0,
the lowest it can take, so its interval contains it only when most lines are censored like the null's, and the clause
failed by construction whenever most lines cross inside the grid.

The simulation. A world gives each held-out line its true mean contrast on the grid: under the theory, stage 3's contrast
C(sigma) from stage3_table.json (written beside the predictions by stage3_predict.py); with the null true, the base map's
cell means of the same (delay, lam) line, where the null's carried crossings are right by construction. The noise is the
base map's per-episode residuals (each episode's contrast minus its cell's mean) of the same (delay, lam, sigma) cell. A
data set draws n base episodes with replacement, the same draw for every cell of every line, because the held-out
reports share their evaluation episodes, and adds each drawn episode's residuals to the true means. It is then scored by
claim_a2_score's rule on claim_a2_score's draws (the pinned scorer's, at RESAMPLES resamples): the placed crossings and
the median errors are score_phase_predictions' (placements below is its rule vectorised over resamples, and a test holds
the two equal), and the resampled means are taken through resample counts, equal to the scorer's up to rounding. The
data sets come from a stream of their own keyed by the seed, so they are independent of the resampling draws and the
same in every world and setting.

A data set passes when the upper bound of D's [1.25, 98.75] percentile interval is below 0. The Monte Carlo standard
error of a share is binomial; in false_pass_limit it is taken at the level 0.0125 itself, so the limit is fixed by the
number of data sets before any simulation runs.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from claim_a2_score import ALPHA, PERCENTILES, draws
from claim_a_family_gate import FAMILY_SIZE, PER_SETTING, discriminating_counts
from null_phase_predictions import load_settings, null_predictions
from score_phase_predictions import _percentiles, measured_lines

CONTRAST = "planned_once_minus_greedy"  # the contrast stage 3's C is
N = 200  # evaluation episodes per cell of each held-out report
DATASETS = 400
RESAMPLES = 2000
SEED = 0
DATA_STREAM = 1  # the data sets' generator is seeded with (SEED, DATA_STREAM), apart from the resampling draws'
POWER = 0.80
FALSE_PASS = ALPHA


def placements(grid: np.ndarray, means: np.ndarray, beyond: int) -> np.ndarray:
    """The placed measured crossing of every row of `means` (..., sigmas): score_phase_predictions.crossing, then line_error's clamp.

    The crossing is the last change into the sign `beyond` among the nonzero means: an exact zero between that change's
    two nonzero means if there is one (the first such), else their linear interpolation. A row whose last nonzero mean
    has the sign `beyond` and no earlier one lacks it crossed below the grid; any other row without a crossing, an
    all-zero row included, crosses above it. Placements are clamped to [smallest positive sigma, largest sigma].
    `grid` must be ascending.
    """
    low, high = float(grid[grid > 0].min()), float(grid.max())
    at = np.arange(means.shape[-1])
    nonzero = means != 0
    sign = np.sign(means)

    def pick(values: np.ndarray, index: np.ndarray) -> np.ndarray:
        return np.take_along_axis(values, index[..., None], axis=-1)[..., 0]

    last = np.where(nonzero, at, -1).max(axis=-1)
    last_sign = np.where(last >= 0, pick(sign, np.maximum(last, 0)), 0)
    before = np.where(nonzero & (sign != beyond), at, -1).max(axis=-1)  # the last nonzero mean without the sign beyond
    crossed = (last_sign == beyond) & (before >= 0)
    b = np.maximum(before, 0)
    a = np.where(nonzero & (at > b[..., None]), at, at[-1]).min(axis=-1)  # the next nonzero mean; it exists where crossed
    m0, m1 = pick(means, b), pick(means, a)
    with np.errstate(divide="ignore", invalid="ignore"):
        interpolated = grid[b] + (grid[a] - grid[b]) * m0 / (m0 - m1)
    value = np.where(a > b + 1, grid[np.minimum(b + 1, at[-1])], interpolated)  # the means between b and a are exact zeros
    return np.where(crossed, np.clip(value, low, high), np.where(last_sign == beyond, low, high))


def placed_prediction(grid: np.ndarray, prediction: tuple[float | None, int], beyond: int) -> float:
    """A predicted (sigma_star, sign_at_max_sigma) placed by line_error's rule."""
    low, high = float(grid[grid > 0].min()), float(grid.max())
    crossing_at, sign = prediction
    if crossing_at is None:
        return low if sign == beyond else high
    return min(max(crossing_at, low), high)


def resample_counts(n: int, resamples: int, seed: int) -> np.ndarray:
    """(resamples, n): how often each episode appears in each of claim_a2_score's draws."""
    index = draws(n, resamples, seed)
    counts = np.zeros(index.shape)
    np.add.at(counts, (np.repeat(np.arange(resamples), n), index.ravel()), 1)
    return counts


def resampled_errors(values: np.ndarray, counts: np.ndarray, grid: np.ndarray, theory: np.ndarray, null: np.ndarray,
                     beyond: int) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """E and E_null on every resample of one data set. values (lines, sigmas, n); counts (resamples, n); theory, null (lines,) placed."""
    lines, sigmas, n = values.shape
    means = (values.reshape(lines * sigmas, n) @ counts.T / n).reshape(lines, sigmas, -1).transpose(0, 2, 1)
    placed = placements(grid, means, beyond)
    e = np.median(np.abs(np.log(placed / theory[:, None])), axis=0)
    e_null = np.median(np.abs(np.log(placed / null[:, None])), axis=0)
    return e, e_null


def simulate(curves: np.ndarray, residuals: np.ndarray, theory: np.ndarray, null: np.ndarray, grid: np.ndarray, beyond: int,
             n: int, datasets: int, resamples: int, seed: int) -> dict:  # fmt: skip
    """Pass counts over simulated data sets of one world.

    curves (lines, sigmas): the true mean contrast; residuals (lines, sigmas, base episodes); theory, null (lines,): the
    placed predicted crossings.
    """
    counts = resample_counts(n, resamples, seed)
    rng = np.random.default_rng((seed, DATA_STREAM))
    passes = 0
    for _ in range(datasets):
        drawn = rng.integers(residuals.shape[-1], size=n)
        e, e_null = resampled_errors(curves[..., None] + residuals[..., drawn], counts, grid, theory, null, beyond)
        passes += _percentiles(e - e_null, PERCENTILES)[1] < 0
    return {"datasets": datasets, "passes": int(passes)}


def false_pass_limit(datasets: int) -> float:
    """The largest false-pass share, with the null true, at which the family still launches: FALSE_PASS plus two binomial
    Monte Carlo standard errors at that level over `datasets` data sets (arena/2026-11-29-claim-a-second-test-amendment.md)."""
    return FALSE_PASS + 2.0 * math.sqrt(FALSE_PASS * (1.0 - FALSE_PASS) / datasets)


def launches(joint: dict, null_true: dict) -> bool:
    """D2(c) as amended: joint simulated power at least POWER, and a false-pass share with the null true at most false_pass_limit."""
    return (joint["passes"] / joint["datasets"] >= POWER
            and null_true["passes"] / null_true["datasets"] <= false_pass_limit(null_true["datasets"]))  # fmt: skip


def base_cells(base_map: dict, grid: np.ndarray) -> dict[tuple[int, float], tuple[np.ndarray, np.ndarray]]:
    """(delay, lam) -> the base map's cell means (sigmas,) and per-episode residuals (sigmas, episodes) on the grid."""
    out = {}
    for key, (sigmas, values) in measured_lines([base_map], CONTRAST)[0].items():
        rows = [int(np.flatnonzero(sigmas == s)[0]) for s in grid]
        mean = values[rows].mean(axis=1)
        out[key[3:]] = (mean, values[rows] - mean[:, None])
    return out


def world(settings: list[tuple], truth: dict, base: dict, theory: dict, null: dict, grid: np.ndarray, beyond: int) -> tuple:
    """simulate()'s arrays for every line of `settings`: true curves, base residuals, placed theory and null crossings."""
    keys = [(*s, delay, lam) for s in settings for delay, lam in sorted(base)]
    missing = [k for k in keys if k not in truth or k not in theory or k not in null]
    if missing:
        raise ValueError(f"{len(missing)} line(s) lack a true curve or a prediction, the first (kappa, delta, horizon, delay, lam) = {missing[0]}")
    curves = np.stack([np.asarray(truth[k], dtype=float) for k in keys])
    if curves.shape[1] != len(grid) or not np.isfinite(curves).all():
        raise ValueError(f"every true curve must hold one finite value per sigma of the grid {grid.tolist()}")
    residuals = np.stack([base[k[3:]][1] for k in keys])
    return (curves, residuals, np.array([placed_prediction(grid, theory[k], beyond) for k in keys]),
            np.array([placed_prediction(grid, null[k], beyond) for k in keys]))  # fmt: skip


def _share(count: int, total: int) -> str:
    p = count / total
    return f"{p:.4f} (Monte Carlo SE {np.sqrt(p * (1 - p) / total):.4f}; {count} of {total} data sets)"


def _label(setting: tuple) -> str:
    return f"kappa {setting[0]}, delta {setting[1]}, horizon {setting[2]}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, help="the theory's predictions for the candidate settings")
    parser.add_argument("table", type=Path, help="stage3_table.json, written beside the predictions by stage3_predict.py")
    parser.add_argument("base_map", type=Path, help="the pinned dev map at the base setting")
    parser.add_argument("settings", type=Path)
    args = parser.parse_args()
    try:
        theory = json.loads(args.predictions.read_text(encoding="utf-8"))
        table = json.loads(args.table.read_text(encoding="utf-8"))
        base_map = json.loads(args.base_map.read_text(encoding="utf-8"))
        spec = json.loads(args.settings.read_text(encoding="utf-8"))
        settings = load_settings(args.settings)
        if theory["contrast"] != CONTRAST:
            raise ValueError(f"the predictions are for {theory['contrast']!r}; stage 3's table is {CONTRAST!r}")
        grid = np.asarray(spec["sigmas"], dtype=float)
        if not (np.diff(grid) > 0).all():
            raise ValueError("the settings file's sigmas must be ascending, the order stage 3's C follows")
        counts = discriminating_counts(theory, base_map, spec)
        beyond = theory["sign_beyond_crossing"]
        base = base_cells(base_map, grid)
        key = ("kappa", "delta", "horizon", "delay", "lam")
        predicted = {tuple(r[k] for k in key): (r["sigma_star"], r["sign_at_max_sigma"]) for r in theory["lines"]}
        carried = {tuple(r[k] for k in key): (r["sigma_star"], r["sign_at_max_sigma"])
                   for r in null_predictions(base_map, CONTRAST, beyond, settings)["lines"]}  # fmt: skip
        stage3 = {tuple(r[k] for k in key): r["C"] for r in table}
    except (KeyError, ValueError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
    order = [(s["kappa"], s["delta"], s["horizon"]) for s in settings]
    for setting in order:
        print(f"{_label(setting)}: {counts[setting][0]} of {counts[setting][1]} lines discriminating")
    eligible = [s for s in order if counts[s][0] >= PER_SETTING]
    if len(eligible) < FAMILY_SIZE:
        print(f"NO TEST: {len(eligible)} setting(s) with at least {PER_SETTING} of 20 lines discriminating, {FAMILY_SIZE} needed")
        return 1

    def run(family: list[tuple], truth: dict) -> dict:
        try:
            arrays = world(family, truth, base, predicted, carried, grid, beyond)
        except ValueError as exc:
            parser.error(f"ValueError: {exc}")
        return simulate(*arrays, grid, beyond, N, DATASETS, RESAMPLES, SEED)

    passes = {}
    for setting in eligible:
        passes[setting] = run([setting], stage3)["passes"]
        print(f"{_label(setting)}: pass probability {_share(passes[setting], DATASETS)}")
    family = sorted(eligible, key=lambda s: (-passes[s], -counts[s][0], order.index(s)))[:FAMILY_SIZE]
    joint = run(family, stage3)
    null_true = run(family, {(*s, *line): cell[0] for s in family for line, cell in base.items()})
    print(f"family {[list(s) for s in family]}: joint pass probability {_share(joint['passes'], DATASETS)}")
    limit = false_pass_limit(DATASETS)
    print(f"null true: false-pass share {_share(null_true['passes'], DATASETS)}")
    ok = launches(joint, null_true)
    print(("FAMILY LAUNCHES" if ok else "NO TEST") + f": family {[list(s) for s in family]}, needing joint power at least {POWER} and a "
          f"false-pass share at most {FALSE_PASS} plus two Monte Carlo standard errors at that level, {limit:.4f}")  # fmt: skip
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
