"""Known-effect calibration of A-acc's percentile bootstrap: a planted closure with error log 1.25, coverage and rejection rates.

    python experiments/claim_a_acc_calibration.py predictions/claim-a-2026-11-29/stage3_table.json \\
        runs/phase/phase_20261126_184038_27744.json runs/claim_a_acc_design/lattice_seed<seed>.json --out runs/claim_a_acc_design \\
        [--power runs/claim_a_acc_design/power_<stamp>.json]

The report of 2026-11-29 (section 6) noted that the percentile bootstrap of medians of censored errors has no established
coverage and that no known-effect calibration had been run. This script runs one on the design-time world of
experiments/claim_a_acc_power.py with the theory's curve true: the truth T places every crossing exactly; the planted
closure P is T with every crossing shifted up by log 1.25 (sigma* x 1.25), so its per-line error is log 1.25 wherever
the measured placement is exact; Q is T shifted down by the same amount. Over the data sets, each scored on the
population where T, P and Q all place inside the grid, it reports: coverage, the share whose 95% percentile interval of
E_P contains log 1.25, nominal 0.95; one-sided coverage, the share whose 97.5th percentile of D = E_T - E_P (its true
value -log 1.25 on every line) lies at or above -log 1.25, nominal 0.975; size, the share rejecting P against Q (true D 0;
P and Q have equal error on every line) under the one-sided rule, nominal at most 0.025; and the known-effect rejection
rate, the share rejecting T against P. Each share carries its Monte Carlo standard error and exact 95% interval. The
mean of the point E_P minus log 1.25 is reported as its bias. The settings are the power file's draw when --power is
given, else the lattice file's first DRAW settings; both spread models are run. Reads no file under runs/claim_a/.
"""

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from claim_a_acc_nulls import SETTING_KEYS
from claim_a_acc_power import (BEYOND, CONTRAST, DATASETS, DRAW, N, RESAMPLES, SEED, SPREAD_MODELS, base_crossings, clopper_pearson, datasets,
                               design_lines, residual_correlation, spreads)  # fmt: skip
from claim_a_acc_score import UPPER, errors, paired_d
from claim_a_power import placements, resample_counts
from null_phase_predictions import load_settings
from score_phase_predictions import _percentiles, measured_lines

PLANTED = math.log(1.25)


def planted_placements(grid: np.ndarray, truth_placed: np.ndarray, factor: float) -> np.ndarray:
    """The truth's placed crossings moved by `factor` and clamped to the grid's censoring range."""
    low, high = float(grid[grid > 0].min()), float(grid.max())
    return np.clip(truth_placed * factor, low, high)


def calibrate(world: dict, sd: np.ndarray, rho: float, grid: np.ndarray, count: int, resamples: int, seed: int) -> dict:
    """Coverage and rejection counts over `count` data sets of the theory-true world."""
    truth = world["placed"]["theory"]
    planted = {"T": truth, "P": planted_placements(grid, truth, math.exp(PLANTED)), "Q": planted_placements(grid, truth, math.exp(-PLANTED))}
    low, high = float(grid[grid > 0].min()), float(grid.max())
    mask = np.all([(p > low) & (p < high) for p in planted.values()], axis=0)
    if not mask.any():
        raise ValueError("no line is interior for the truth and both planted closures")
    counts = resample_counts(N, resamples, seed)
    tally = {"covers_E_P": 0, "covers_D_one_sided": 0, "rejects_P_vs_Q": 0, "rejects_Q_vs_P": 0, "rejects_T_vs_P": 0}
    bias = []
    for values, _ in datasets(world, world["curves"]["theory"], sd, rho, grid, BEYOND, N, count, seed):
        lines, sigmas, n = values.shape
        means = (values.reshape(lines * sigmas, n) @ counts.T / n).reshape(lines, sigmas, -1).transpose(0, 2, 1)
        measured, point = placements(grid, means, BEYOND), placements(grid, values.mean(axis=2), BEYOND)
        e = {name: errors(measured, p) for name, p in planted.items()}
        e_p_point = float(np.median(errors(point, planted["P"])[mask]))
        lo, hi = _percentiles(np.median(e["P"][mask], axis=0), [2.5, 97.5])
        tally["covers_E_P"] += lo <= PLANTED <= hi
        tally["covers_D_one_sided"] += _percentiles(paired_d(e["T"], e["P"], mask), [UPPER])[0] >= -PLANTED
        tally["rejects_P_vs_Q"] += _percentiles(paired_d(e["P"], e["Q"], mask), [UPPER])[0] < 0
        tally["rejects_Q_vs_P"] += _percentiles(paired_d(e["Q"], e["P"], mask), [UPPER])[0] < 0
        tally["rejects_T_vs_P"] += _percentiles(paired_d(e["T"], e["P"], mask), [UPPER])[0] < 0
        bias.append(e_p_point - PLANTED)
    nominal = {"covers_E_P": 0.95, "covers_D_one_sided": 0.975, "rejects_P_vs_Q": 0.025, "rejects_Q_vs_P": 0.025, "rejects_T_vs_P": None}
    shares = {}
    for name, k in tally.items():
        p = k / count
        shares[name] = {"share": p, "count": int(k), "datasets": count, "monte_carlo_se": math.sqrt(p * (1 - p) / count),
                        "clopper_pearson_95": clopper_pearson(int(k), count), "nominal": nominal[name]}  # fmt: skip
    return {"population_size": int(mask.sum()), "lines": int(len(mask)), "planted_log_shift": PLANTED, "shares": shares,
            "E_P_bias": {"mean": float(np.mean(bias)), "sd": float(np.std(bias, ddof=1))}}  # fmt: skip


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("table", type=Path)
    parser.add_argument("base_map", type=Path)
    parser.add_argument("lattice", type=Path)
    parser.add_argument("--power", type=Path, help="a power file whose draw names the settings")
    parser.add_argument("--out", type=Path, required=True)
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
        if args.power is not None:
            drawn = json.loads(args.power.read_text(encoding="utf-8"))["draw"]
            if len(drawn) != DRAW:
                raise ValueError(f"the power file names {len(drawn)} drawn settings, not {DRAW}")
        else:
            drawn = load_settings(args.lattice)[:DRAW]
        settings = [tuple(s[k] for k in SETTING_KEYS) for s in drawn]
        grid = np.asarray(lattice["sigmas"], dtype=float)
        base_lines, _ = measured_lines([base_map], CONTRAST)
        inst = base_map["instance"]
        base = base_crossings(base_lines, BEYOND)
        rho = residual_correlation(base_lines)
        world = design_lines(table, settings, grid, base, (inst["kappa"], inst["delta"], inst["horizon_quarters"]), BEYOND)
        results = {}
        for model in SPREAD_MODELS:
            sd = np.stack([spreads(base_lines, grid, model)[k[3:]] for k in world["keys"]])
            results[model] = calibrate(world, sd, rho, grid, args.datasets, args.resamples, args.seed)
    except (KeyError, ValueError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
    summary = []
    for model, r in results.items():
        summary.append(f"spread {model}: population {r['population_size']} of {r['lines']} lines; " + "; ".join(
            f"{name} {s['share']:.4f} ({s['count']} of {s['datasets']}; nominal {s['nominal']})" for name, s in r["shares"].items())
            + f"; E_P bias mean {r['E_P_bias']['mean']:.4f}")  # fmt: skip
    print("\n".join(summary))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = {"written": stamp,
           "inputs": {"table": str(args.table), "table_sha256": _sha256(args.table), "base_map": str(args.base_map), "base_map_sha256": _sha256(args.base_map),
                      "lattice": str(args.lattice), "lattice_sha256": _sha256(args.lattice), "power": None if args.power is None else str(args.power)},  # fmt: skip
           "parameters": {"n": N, "datasets": args.datasets, "resamples": args.resamples, "seed": args.seed, "settings": drawn, "grid": grid.tolist(),
                          "residual_correlation_rho": rho, "planted_log_shift": PLANTED},  # fmt: skip
           "blindness": "no file under runs/claim_a/ was read; the world is the theory-true design-time world of claim_a_acc_power.py",
           "results": results, "summary": summary}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"calibration_{stamp}.json"
    with path.open("x", encoding="utf-8") as handle:  # a new file every run; nothing under runs/ is rewritten
        json.dump(out, handle, indent=1)
        handle.write("\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
