"""Score a long-run report of experiments/sampling_vs_mixing.py against its second-order prediction.

    python experiments/score_sampling.py <report> [--expect-cells N] [--expect-replicates N] [--json]

Primary quantity: rho, the measured sampled-minus-mixed gap pooled over the report's cells relative to the pooled
prediction. Per replicate seed s, rho_s = sum_c gap_{c,s} / sum_c prediction_c, a ratio of sums, so a cell with a
small prediction carries little weight and no cell is excluded. The replicates are independent, so the mean of
rho_s has a Student-t interval.

Verdict, one test on rho with margin M = 0.05, and a per-cell guard so that the pooled ratio cannot hide a cell:
  pass          the 95% interval of mean rho lies inside [1 - M, 1 + M], and no cell is off
  fail          the interval lies entirely outside [1 - M, 1 + M], or some cell is off
  inconclusive  otherwise
A cell is off when the Bonferroni interval of its own ratio, mean over seeds of gap_{c,s} / prediction_c at the
two-sided level 1 - 0.05 / (number of cells), lies entirely outside [1 - G, 1 + G], G = 0.15. The interval of rho inside
(-M, M) is printed as a separate reading, "equivalent to no effect"; it is a fail.

Secondary, no verdict:
- per cell, a one-sided upper bound on the gap at level 0.05 / (number of cells) (Bonferroni), and the count of
  cells whose bound is below 0;
- per cell, the relative error (mean gap - prediction) / |prediction|.

--expect-cells and --expect-replicates make the scorer refuse a report that does not hold the preregistered grid.

Only the numbers this file computes are printed, and only after the verdict line. Nothing is read from any other
report.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import t_interval  # noqa: E402

MARGIN = 0.05
CELL_BAND = 0.15
LEVEL = 0.95


def verdict(lo: float, hi: float, margin: float = MARGIN) -> str:
    if 1.0 - margin <= lo and hi <= 1.0 + margin:
        return "pass"
    if hi < 1.0 - margin or lo > 1.0 + margin:
        return "fail"
    return "inconclusive"


def score(report: dict, expect_cells: int | None = None, expect_replicates: int | None = None) -> dict:
    cells = report["cells"]
    if not cells:
        raise ValueError("the report has no cells")
    if report["args"]["horizon"] != "long-run" or report["args"]["policy"] != "stationary":
        raise ValueError("only a long-run report of the stationary policy has a prediction to score against")
    n = len(report["policy_seeds"])
    if expect_cells is not None and len(cells) != expect_cells:
        raise ValueError(f"the report holds {len(cells)} cells, not the preregistered {expect_cells}")
    if expect_replicates is not None and n != expect_replicates:
        raise ValueError(f"the report holds {n} replicate seeds, not the preregistered {expect_replicates}")
    gaps = np.array([c["gap_conditional_values"] for c in cells], dtype=float)  # (cells, seeds)
    preds = np.array([c["prediction"] for c in cells], dtype=float)
    if gaps.shape != (len(cells), n) or not np.isfinite(gaps).all() or not np.isfinite(preds).all():
        raise ValueError("every cell needs one finite gap per replicate seed and a finite prediction")
    if preds.sum() == 0.0:
        raise ValueError("the pooled prediction is zero, so rho is undefined")
    if (preds == 0.0).any():
        raise ValueError("a cell's prediction is zero, so its ratio is undefined")
    rho = gaps.sum(0) / preds.sum()
    ci = t_interval(rho, LEVEL)
    lo, hi = ci["mean"] - ci["half_width"], ci["mean"] + ci["half_width"]
    bonferroni = 1.0 - 2 * 0.05 / len(cells)  # two-sided level whose upper end is the one-sided 0.05 / cells bound
    cell_level = 1.0 - 0.05 / len(cells)  # two-sided Bonferroni level of each cell's ratio interval
    per_cell = []
    for c, g, p in zip(cells, gaps, preds):
        b = t_interval(g, bonferroni)
        ratio = t_interval(g / p, cell_level)
        r_lo, r_hi = ratio["mean"] - ratio["half_width"], ratio["mean"] + ratio["half_width"]
        per_cell.append({"class_sizes": c["class_sizes"], "kappa": c["kappa"], "delta": c["delta"], "lam": c["lam"], "delay": c["delay"],
                         "prediction": float(p), "gap_mean": b["mean"], "upper_bound": b["mean"] + b["half_width"],
                         "relative_error": (b["mean"] - p) / abs(p), "ratio_interval": [r_lo, r_hi],
                         "off": r_hi < 1.0 - CELL_BAND or r_lo > 1.0 + CELL_BAND})  # fmt: skip
    pooled = verdict(lo, hi)
    off = sum(c["off"] for c in per_cell)
    return {
        "verdict": "fail" if off else pooled,
        "pooled_verdict": pooled,
        "cells_off": off,
        "cell_band": CELL_BAND,
        "rho_mean": ci["mean"],
        "rho_interval": [lo, hi],
        "level": LEVEL,
        "margin": MARGIN,
        "equivalent_to_no_effect": -MARGIN < lo and hi < MARGIN,
        "cells": len(cells),
        "replicates": n,
        "cells_with_upper_bound_below_zero": sum(c["upper_bound"] < 0 for c in per_cell),
        "per_cell": per_cell,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--expect-cells", type=int, help="refuse a report that does not hold this many cells")
    parser.add_argument("--expect-replicates", type=int, help="refuse a report that does not hold this many replicate seeds")
    parser.add_argument("--json", action="store_true", help="print the whole result as JSON")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    result = score(report, args.expect_cells, args.expect_replicates)
    result |= {"report_sha256": hashlib.sha256(args.report.read_bytes()).hexdigest(),
               "score_sampling_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "tier": report.get("tier"), "prereg_slug": report.get("prereg_slug"), "prereg_sha256": report.get("prereg_sha256")}  # fmt: skip
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"verdict: {result['verdict']}")
    print(f"rho {result['rho_mean']:.4f}, {LEVEL:.0%} interval [{result['rho_interval'][0]:.4f}, {result['rho_interval'][1]:.4f}], margin {MARGIN}")
    print(f"pooled verdict {result['pooled_verdict']}, cells off the [{1 - CELL_BAND:.2f}, {1 + CELL_BAND:.2f}] band: {result['cells_off']}")
    print(f"equivalent to no effect: {result['equivalent_to_no_effect']}")
    print(f"cells {result['cells']}, replicates {result['replicates']}, cells with Bonferroni upper bound below 0: "
          f"{result['cells_with_upper_bound_below_zero']}")  # fmt: skip
    print(f"report {result['report_sha256']}, scorer {result['score_sampling_sha256']}, tier {result['tier']}, prereg {result['prereg_slug']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
