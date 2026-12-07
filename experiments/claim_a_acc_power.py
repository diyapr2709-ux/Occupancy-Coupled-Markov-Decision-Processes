"""A-acc's pre-launch power and severity gate (pending/2026-11-30-claim-a-next-test-design.md, E1a and E1b), simulated.

    python experiments/claim_a_acc_power.py predictions/claim-a-2026-11-29/stage3_table.json \\
        runs/phase/phase_20261126_184038_27744.json runs/claim_a_acc_design/lattice_seed<seed>.json \\
        --out runs/claim_a_acc_design

The gate, per setting: (a) power, with the theory's curve true the rule of experiments/claim_a_acc_score.py passes on at
least POWER of the simulated data sets; (b) severity, with the gain x0.75 curve true, and again with the gain x1.25 curve
true, the rule fails the unscaled theory on at least SEVERITY of the data sets. Both must hold under both spread models
below. The settings are taken in the lattice file's committed permutation order, and the draw is the first DRAW settings
that pass; the joint 4-setting world is then simulated too. The no-fold variant is a reported predictor, not a rule
comparator (claim_a_acc_score.RULE): its world is simulated and reported, and each world also records how often the rule
would pass with no-fold added to it, so that choice can be checked. For every predictor the median |log ratio| of its
placed crossing to the theory's on the interior lines is printed; it comes from predictions alone.

The design-time world. The true contrast curve of a line is the stage-3 closure's C(sigma) from stage3_table.json (a
prediction, never a measured held-out value), given on the 7-sigma grid {0, 0.025, ..., 0.8}, interpolated linearly in
log sigma to the half-octave grid and extrapolated linearly in log sigma beyond 0.8 from its last two points. Its variants
are the closure's own: gain x s keeps C(0) = -G0 and scales the noise gain, C_s = -G0 + s (C + G0); the no-fold world
shifts the theory's curve in log sigma so that its crossing is the table's no-fold placement. The noise is synthetic,
Gaussian, at the pinned dev map's spreads: each (delay, lam) line's per-episode contrast SD at the map's sigmas,
interpolated linearly in sigma, and beyond the map's largest sigma either held ("hold") or extrapolated linearly from
the last two measured sigmas ("linear"). Episodes are shared by every cell, as in a real report, so each episode carries a
common standard normal weighted by sqrt(rho) beside its own, with rho the map's mean off-diagonal residual correlation
across cells. The predictors: the theory and its variants are the crossings of their own curves on the grid; N2 and N1
are experiments/claim_a_acc_nulls.py's rules on the dev map's measured crossings, N1's gap at the new setting being the
true C(0) plus the noise of a COLUMN_EPISODES-episode dev column, drawn afresh per data set. The population is fixed per
data set from those predictions alone, as the real test fixes it from predictions before any measurement. A data set is
scored on RESAMPLES inner resamples (the first RESAMPLES of the test's draws); the data sets come from a stream keyed by
(SEED, DATA_STREAM), the same in every world, so worlds differ only in their true curves.

Reads no file under runs/claim_a/. Prints and writes probabilities, counts, intervals and hashes, never a crossing.
"""

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from claim_a2_score import draws
from claim_a_acc_nulls import SETTING_KEYS
from claim_a_acc_score import RULE, UPPER, errors, paired_d
from claim_a_power import placed_prediction, placements, resample_counts
from null_phase_predictions import load_settings
from score_phase_predictions import _percentiles, crossing, measured_lines

CONTRAST = "planned_once_minus_greedy"
BEYOND = 1
TABLE_GRID = (0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)
N = 200
COLUMN_EPISODES = 40
DATASETS = 400
RESAMPLES = 2000
SEED = 0
DATA_STREAM = 1
POWER = 0.80
SEVERITY = 0.80
DRAW = 4
GAINS = {"gain_x0.75": 0.75, "gain_x1.25": 1.25}
WORLDS = ("theory", "gain_x0.75", "gain_x1.25", "no_fold")
GATE_WORLDS = ("theory", "gain_x0.75", "gain_x1.25")
PREDICTORS = (*RULE, "no_fold")  # every comparator placed; RULE enters the gate, no_fold is reported
SPREAD_MODELS = ("hold", "linear")


# ---------------------------------------------------------------- curves


def log_interp(grid_from: np.ndarray, curve: np.ndarray, grid_to: np.ndarray) -> np.ndarray:
    """A curve resampled onto grid_to: sigma 0 keeps the value at 0, positive sigmas are linear in log sigma, with linear
    extrapolation from the two end points on each side. Both grids are ascending and start at 0."""
    if grid_from[0] != 0.0 or grid_to[0] != 0.0 or len(grid_from) < 3:
        raise ValueError("both grids must start at 0 and the source must hold at least two positive sigmas")
    x, y = np.log(grid_from[1:]), np.asarray(curve, dtype=float)[1:]
    t = np.log(grid_to[1:])
    out = np.interp(t, x, y)
    below, above = t < x[0], t > x[-1]
    out[below] = y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (t[below] - x[0])
    out[above] = y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (t[above] - x[-1])
    return np.concatenate([[float(curve[0])], out])


def variant_curve(curve: np.ndarray, gap0: float, scale: float) -> np.ndarray:
    """The closure's gain x scale variant: C(0) = -gap0 kept, the gain over it scaled."""
    return -gap0 + scale * (np.asarray(curve, dtype=float) + gap0)


def shifted_curve(grid: np.ndarray, curve: np.ndarray, factor: float) -> np.ndarray:
    """The curve read at sigma / factor, so that its crossing moves by the factor."""
    return log_interp(grid, curve, np.concatenate([[0.0], grid[1:] / factor]))


# ---------------------------------------------------------------- the dev map's spreads and crossings


def residual_correlation(base_lines: dict) -> float:
    """Mean off-diagonal correlation of per-episode residuals across the map's cells with positive spread."""
    residuals = np.stack([v[i] - v[i].mean() for _, (sigmas, v) in sorted(base_lines.items()) for i in range(len(sigmas)) if v[i].std() > 0])
    corr = np.corrcoef(residuals)
    return float(corr[~np.eye(len(corr), dtype=bool)].mean())


def spreads(base_lines: dict, grid: np.ndarray, model: str) -> dict[tuple[int, float], np.ndarray]:
    """(delay, lam) -> the per-episode contrast SD on the grid, from the map's cell SDs by linear interpolation in sigma and,
    beyond the map's largest sigma, held or extrapolated linearly from the last two measured sigmas."""
    if model not in SPREAD_MODELS:
        raise ValueError(f"unknown spread model {model!r}")
    out = {}
    for (_, _, _, delay, lam), (sigmas, values) in base_lines.items():
        sd = values.std(axis=1, ddof=1)
        on_grid = np.interp(grid, sigmas, sd)
        above = grid > sigmas[-1]
        if model == "linear":
            slope = (sd[-1] - sd[-2]) / (sigmas[-1] - sigmas[-2])
            on_grid[above] = np.maximum(sd[-1] + slope * (grid[above] - sigmas[-1]), 0.0)
        out[(delay, lam)] = on_grid
    return out


def base_crossings(base_lines: dict, beyond: int) -> dict[tuple[int, float], dict]:
    """(delay, lam) -> the base line's measured crossing, its sign at the largest sigma, its noise-free gap and the gap's SD."""
    out = {}
    for (_, _, _, delay, lam), (sigmas, values) in base_lines.items():
        means = values.mean(axis=1)
        sigma_star, sign = crossing(sigmas, means, beyond)
        at_zero = int(np.flatnonzero(sigmas == 0.0)[0])
        out[(delay, lam)] = {"sigma_star": sigma_star, "sign": sign, "gap": -beyond * float(means[at_zero]), "gap_sd": float(values[at_zero].std(ddof=1))}
    return out


# ---------------------------------------------------------------- the design-time world


def n2_prediction(base: dict, setting: tuple, kappa_base: float, delta_base: float) -> tuple[float | None, int]:
    if base["sigma_star"] is None:
        return (None, base["sign"])
    return (base["sigma_star"] * math.sqrt((setting[0] + setting[1]) / (kappa_base + delta_base)), base["sign"])


def n1_placed(grid: np.ndarray, base: list[dict], gaps_new: np.ndarray, beyond: int) -> np.ndarray:
    """N1's placed crossing per line for measured gaps at the new setting: rescaled, carried, or below the grid."""
    out = np.empty(len(base))
    for i, (line, gap_new) in enumerate(zip(base, gaps_new)):
        if line["sigma_star"] is None or line["gap"] <= 0:
            prediction = (line["sigma_star"], line["sign"])
        elif gap_new <= 0:
            prediction = (None, beyond)
        else:
            prediction = (line["sigma_star"] * math.sqrt(gap_new / line["gap"]), line["sign"])
        out[i] = placed_prediction(grid, prediction, beyond)
    return out


def design_lines(table: list[dict], settings: list[tuple], grid: np.ndarray, base: dict, base_setting: tuple, beyond: int) -> dict:
    """Every line of `settings` from the stage-3 table: true curves per world, fixed predictions, and the N1 inputs."""
    rows = {tuple(r[k] for k in (*SETTING_KEYS, "delay", "lam")): r for r in table}
    keys = [(*s, delay, lam) for s in settings for delay, lam in sorted(base)]
    missing = [k for k in keys if k not in rows]
    if missing:
        raise ValueError(f"{len(missing)} line(s) have no stage-3 row, the first (kappa, delta, horizon, delay, lam) = {missing[0]}")
    curves = {world: [] for world in WORLDS}
    predictions = {name: [] for name in ("theory", *PREDICTORS) if name != "N1"}
    for key in keys:
        row = rows[key]
        if len(row["C"]) != len(TABLE_GRID):
            raise ValueError(f"the stage-3 row for {key} does not hold one C per sigma of {TABLE_GRID}")
        truth = log_interp(np.asarray(TABLE_GRID), row["C"], grid)
        theory = crossing(grid, truth, beyond)
        curves["theory"].append(truth)
        predictions["theory"].append(theory)
        for name, scale in GAINS.items():
            curve = variant_curve(truth, row["G0"], scale)
            curves[name].append(curve)
            predictions[name].append(crossing(grid, curve, beyond))
        no_fold = row["nofold"]
        if TABLE_GRID[1] < no_fold < TABLE_GRID[-1]:
            predictions["no_fold"].append((no_fold, beyond))
            curves["no_fold"].append(shifted_curve(grid, truth, no_fold / theory[0]) if theory[0] is not None else truth)
        else:
            predictions["no_fold"].append((None, -beyond if no_fold >= TABLE_GRID[-1] else beyond))
            curves["no_fold"].append(truth)
        predictions["N2"].append(n2_prediction(base[key[3:]], key[:3], base_setting[0], base_setting[1]))
    return {"keys": keys, "curves": {w: np.stack(c) for w, c in curves.items()},
            "placed": {name: np.array([placed_prediction(grid, p, beyond) for p in preds]) for name, preds in predictions.items()},
            "base": [base[k[3:]] for k in keys], "gap_truth": np.array([rows[k]["G0"] for k in keys])}  # fmt: skip


def noise(rng: np.random.Generator, sd: np.ndarray, rho: float, n: int) -> np.ndarray:
    """(lines, sigmas, n) Gaussian noise with the given cell SDs and a common per-episode component of correlation rho."""
    common = rng.standard_normal(n)
    own = rng.standard_normal((*sd.shape, n))
    return sd[..., None] * (math.sqrt(rho) * common + math.sqrt(1.0 - rho) * own)


def datasets(world: dict, truth: np.ndarray, sd: np.ndarray, rho: float, grid: np.ndarray, beyond: int, n: int, count: int, seed: int):
    """Yields (values (lines, sigmas, n), N1's placed crossings (lines,)) for `count` data sets of one world."""
    rng = np.random.default_rng((seed, DATA_STREAM))
    gap_sd = np.array([b["gap_sd"] for b in world["base"]]) / math.sqrt(COLUMN_EPISODES)
    for _ in range(count):
        values = truth[..., None] + noise(rng, sd, rho, n)
        gaps = world["gap_truth"] + rng.normal(0.0, 1.0, len(gap_sd)) * gap_sd
        yield values, n1_placed(grid, world["base"], gaps, beyond)


def interior_mask(grid: np.ndarray, placed: dict[str, np.ndarray], names: tuple[str, ...]) -> np.ndarray:
    """The population: lines placed strictly inside the grid by every named predictor."""
    low, high = float(grid[grid > 0].min()), float(grid.max())
    return np.all([(placed[name] > low) & (placed[name] < high) for name in names], axis=0)


def upper_bounds(values: np.ndarray, counts: np.ndarray, grid: np.ndarray, placed: dict[str, np.ndarray], mask: np.ndarray, beyond: int) -> dict[str, float]:
    """One data set's one-sided bound of D_c for every comparator, on the population."""
    lines, sigmas, n = values.shape
    means = (values.reshape(lines * sigmas, n) @ counts.T / n).reshape(lines, sigmas, -1).transpose(0, 2, 1)
    measured = placements(grid, means, beyond)
    e_theory = errors(measured, placed["theory"])
    return {name: _percentiles(paired_d(e_theory, errors(measured, placed[name]), mask), [UPPER])[0] for name in PREDICTORS}


def simulate(world: dict, truth: np.ndarray, sd: np.ndarray, rho: float, grid: np.ndarray, beyond: int, n: int, count: int, resamples: int, seed: int) -> dict:
    """Pass counts over `count` data sets of one world, under the rule and with no-fold added to it, with the population sizes met."""
    counts = resample_counts(n, resamples, seed)
    passed, passed_with_no_fold, sizes, empty = 0, 0, [], 0
    for values, n1 in datasets(world, truth, sd, rho, grid, beyond, n, count, seed):
        placed = {**world["placed"], "N1": n1}
        mask = interior_mask(grid, placed, ("theory", *RULE))
        if not mask.any():
            empty += 1
            continue
        sizes.append(int(mask.sum()))
        bounds = upper_bounds(values, counts, grid, placed, mask, beyond)
        rule = all(bounds[name] < 0 for name in RULE)
        passed += rule
        passed_with_no_fold += rule and bounds["no_fold"] < 0
    return {"datasets": count, "passes": int(passed), "passes_with_no_fold_in_rule": int(passed_with_no_fold), "empty_population": empty,
            "population_size": {"min": min(sizes), "median": float(np.median(sizes)), "max": max(sizes)} if sizes else None}  # fmt: skip


# ---------------------------------------------------------------- shares and the gate


def clopper_pearson(k: int, n: int, level: float = 0.95) -> list[float]:
    """Exact binomial interval for a share k of n, by bisection on the binomial tail."""
    def cdf(p: float, upto: int) -> float:
        return sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)) for i in range(upto + 1))

    def solve(target, tail, lo=1e-12, hi=1 - 1e-12):
        for _ in range(200):  # tail(p) = P(X >= j | p) rises with p, so a tail above the target means p is too large
            mid = 0.5 * (lo + hi)
            if tail(mid) > target:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    alpha = 1.0 - level
    lower = 0.0 if k == 0 else solve(alpha / 2, lambda p: 1.0 - cdf(p, k - 1))
    upper = 1.0 if k == n else solve(1 - alpha / 2, lambda p: 1.0 - cdf(p, k))
    return [lower, upper]


def share(result: dict) -> dict:
    p = result["passes"] / result["datasets"]
    return {"share": p, "monte_carlo_se": math.sqrt(p * (1 - p) / result["datasets"]), "clopper_pearson_95": clopper_pearson(result["passes"], result["datasets"]),
            "share_with_no_fold_in_rule": result["passes_with_no_fold_in_rule"] / result["datasets"], **result}  # fmt: skip


def gate(results: dict[str, dict[str, dict]], field: str = "share") -> dict:
    """results[model][world] -> whether power under the theory and severity under each gain variant meet the bars under every spread model.

    `field` names the pass share read: "share" for the rule, "share_with_no_fold_in_rule" for the rule with no-fold added.
    """
    checks = {}
    for model, by_world in results.items():
        power = by_world["theory"][field]
        severity = {w: 1.0 - by_world[w][field] for w in GATE_WORLDS if w != "theory"}
        checks[model] = {"power": power, "power_ok": power >= POWER, "severity": severity, "severity_ok": all(s >= SEVERITY for s in severity.values())}
    return {"passes": all(c["power_ok"] and c["severity_ok"] for c in checks.values()), "by_model": checks}


def distance_to_theory(grid: np.ndarray, placed: dict[str, np.ndarray]) -> dict[str, float]:
    """Each predictor's median |log ratio| of its placed crossing to the theory's, over the lines interior for the fixed predictors."""
    mask = interior_mask(grid, placed, [name for name in ("theory", *PREDICTORS) if name in placed])
    return {name: float(np.median(np.abs(np.log(placed[name][mask] / placed["theory"][mask])))) for name in PREDICTORS if name in placed}


def run_setting(settings: list[tuple], world_table: list[dict], grid: np.ndarray, base: dict, base_setting: tuple, spread: dict[str, dict], rho: float,
                datasets_count: int, resamples: int, seed: int) -> dict:  # fmt: skip
    world = design_lines(world_table, settings, grid, base, base_setting, BEYOND)
    out = {}
    for model in SPREAD_MODELS:
        sd = np.stack([spread[model][k[3:]] for k in world["keys"]])
        out[model] = {w: share(simulate(world, world["curves"][w], sd, rho, grid, BEYOND, N, datasets_count, resamples, seed)) for w in WORLDS}
    fixed = [name for name in ("theory", *RULE) if name in world["placed"]]
    return {"settings": [dict(zip(SETTING_KEYS, s)) for s in settings], "lines": len(world["keys"]),
            "interior_fixed_predictors": int(interior_mask(grid, world["placed"], fixed).sum()),
            "median_log_ratio_to_theory": distance_to_theory(grid, world["placed"]), "results": out, "gate": gate(out),
            "gate_with_no_fold_in_rule": gate(out, "share_with_no_fold_in_rule")}  # fmt: skip


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(label: str, entry: dict) -> list[str]:
    lines = [f"{label}: {entry['lines']} lines, {entry['interior_fixed_predictors']} interior for the fixed predictors; gate {'PASS' if entry['gate']['passes'] else 'FAIL'} "
             f"(with no-fold in the rule {'PASS' if entry['gate_with_no_fold_in_rule']['passes'] else 'FAIL'}); "
             "median |log ratio| to the theory " + ", ".join(f"{k} {v:.3f}" for k, v in entry["median_log_ratio_to_theory"].items())]
    for model, by_world in entry["results"].items():
        parts = []
        for world, r in by_world.items():
            value = r["share"] if world == "theory" else 1.0 - r["share"]
            kind = "power" if world == "theory" else "severity"
            parts.append(f"{world} {kind} {value:.4f} ({r['passes']} of {r['datasets']} pass, {r['passes_with_no_fold_in_rule']} with no-fold in the rule; "
                         f"population {r['population_size']})")  # fmt: skip
        lines.append(f"  spread {model}: " + "; ".join(parts))
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("table", type=Path, help="stage3_table.json: the closure's curves at the lattice settings")
    parser.add_argument("base_map", type=Path, help="the pinned dev map whose spreads and crossings are used")
    parser.add_argument("lattice", type=Path, help="claim_a_acc_lattice.py's output: the unspent settings in permutation order, with the grid")
    parser.add_argument("--out", type=Path, required=True, help="directory for the output; a new timestamped file is written")
    parser.add_argument("--datasets", type=int, default=DATASETS)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    table = json.loads(args.table.read_text(encoding="utf-8"))
    base_map = json.loads(args.base_map.read_text(encoding="utf-8"))
    lattice = json.loads(args.lattice.read_text(encoding="utf-8"))
    try:
        if base_map["args"].get("tier") != "dev":
            raise ValueError("the base map must be a dev-tier report")
        settings = [tuple(s[k] for k in SETTING_KEYS) for s in load_settings(args.lattice)]
        grid = np.asarray(lattice["sigmas"], dtype=float)
        base_lines, _ = measured_lines([base_map], CONTRAST)
        inst = base_map["instance"]
        base_setting = (inst["kappa"], inst["delta"], inst["horizon_quarters"])
        base = base_crossings(base_lines, BEYOND)
        rho = residual_correlation(base_lines)
        spread = {model: spreads(base_lines, grid, model) for model in SPREAD_MODELS}
        per_setting, drawn, summary = [], [], []
        for setting in settings:
            entry = run_setting([setting], table, grid, base, base_setting, spread, rho, args.datasets, args.resamples, args.seed)
            per_setting.append(entry)
            summary += _summary(f"kappa {setting[0]}, delta {setting[1]}, horizon {setting[2]}", entry)
            print("\n".join(summary[-1 - len(SPREAD_MODELS):]), flush=True)
            if entry["gate"]["passes"] and len(drawn) < DRAW:
                drawn.append(setting)
        joint = run_setting(drawn, table, grid, base, base_setting, spread, rho, args.datasets, args.resamples, args.seed) if len(drawn) == DRAW else None
    except (KeyError, ValueError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
    if joint:
        summary += _summary(f"joint draw {[list(s) for s in drawn]}", joint)
        print("\n".join(summary[-1 - len(SPREAD_MODELS):]))
    else:
        summary.append(f"NO DRAW: {len(drawn)} of {DRAW} settings passed the gate")
        print(summary[-1])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = {
        "written": stamp,
        "inputs": {"table": str(args.table), "table_sha256": _sha256(args.table), "base_map": str(args.base_map), "base_map_sha256": _sha256(args.base_map),
                   "lattice": str(args.lattice), "lattice_sha256": _sha256(args.lattice)},  # fmt: skip
        "parameters": {"n": N, "column_episodes": COLUMN_EPISODES, "datasets": args.datasets, "resamples": args.resamples, "seed": args.seed, "data_stream": DATA_STREAM,
                       "power_bar": POWER, "severity_bar": SEVERITY, "draw": DRAW, "alpha_one_sided": 1.0 - UPPER / 100.0, "worlds": list(WORLDS),
                       "gate_worlds": list(GATE_WORLDS), "spread_models": list(SPREAD_MODELS), "grid": grid.tolist(), "residual_correlation_rho": rho},  # fmt: skip
        "blindness": "no file under runs/claim_a/ was read; the true curves are stage-3 predictions and the noise is synthetic at the dev map's spreads",
        "per_setting": per_setting,
        "draw": [dict(zip(SETTING_KEYS, s)) for s in drawn],
        "joint": joint,
        "summary": summary,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"power_{stamp}.json"
    with path.open("x", encoding="utf-8") as handle:  # a new file every run; nothing under runs/ is rewritten
        json.dump(out, handle, indent=1)
        handle.write("\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
