"""N3, A-acc's fitted kappa-aware null (pending/2026-11-30-claim-a-next-test-design.md, E2; rule in
decisions/2026-12-07-claim-a.md, "Dev cells for A-acc"): a regression of the measured crossing on the line and the
setting, fitted on dev maps at settings that are not test settings (the base map and maps at spent settings), in the
predictions format. Every A-acc test setting lies outside the training range in kappa or delta, so N3 extrapolates.

    python experiments/claim_a_acc_n3.py runs/phase/<base map>.json runs/phase/<spent map>.json ... \\
        --settings <settings.json> --column runs/phase/<sigma-0 column at each setting>.json ... \\
        --contrast planned_once_minus_greedy --sign-beyond-crossing 1 --max-sigma 0.8 > n3.json

Fit: ordinary least squares of log sigma*_measured on [1, delay, lam, log gap, log kappa, log delta] over every line of
every training map whose crossing lies strictly inside the map cut to sigma <= max_sigma and whose noise-free gap is
positive (gap = -sign_beyond_crossing x the mean contrast at sigma 0). Fewer than MIN_POINTS usable points, or a design
matrix of less than full rank, refuses. Prediction at each setting of the settings file: gap_new from that setting's
dev sigma = 0 column; gap_new <= 0 places the line below the grid (sigma_star null, sign beyond); otherwise
sigma*_new = exp(x' beta) with sign beyond. The training maps must be dev tier, share their evaluation episodes, sit at
distinct settings, and none may be a setting of the settings file; the columns must be dev tier at exactly the settings
file's settings. Output: the predictions format with the coefficients, the number of points and the training maps'
settings and episode seeds, and, descriptively, a leave-one-map-out check: N3 refitted without each training map and
scored on that map's interior crossings (gap from the map's own sigma = 0 cells), beside N1 and N2 rebuilt from the
base map at (kappa, delta) = BASE, as the median |log(predicted / measured)| on the left-out map.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from claim_a_acc_nulls import SETTING_KEYS, gap_at_zero
from null_phase_predictions import load_settings
from score_phase_predictions import crossing, measured_lines
from sweep_phase_diagram import CONTRASTS

MIN_POINTS = 12
BASE = (0.1, 0.05)
FEATURES = ("intercept", "delay", "lam", "log_gap", "log_kappa", "log_delta")


def _setting(report: dict) -> tuple:
    inst = report["instance"]
    return (inst["kappa"], inst["delta"], inst["horizon_quarters"])


def training_points(maps: list[dict], contrast: str, beyond: int, max_sigma: float | None) -> tuple[np.ndarray, np.ndarray]:
    """(X, y): one row per usable line of every training map."""
    rows, targets = [], []
    for report in maps:
        kappa, delta, _ = _setting(report)
        lines, _ = measured_lines([report], contrast)
        for (_, _, _, delay, lam), (sigmas, values) in sorted(lines.items()):
            if max_sigma is not None:
                keep = sigmas <= max_sigma
                sigmas, values = sigmas[keep], values[keep]
            means = values.mean(axis=1)
            at_zero = np.flatnonzero(sigmas == 0.0)
            if len(at_zero) != 1:
                raise ValueError(f"the map at {_setting(report)} must measure sigma = 0 once on line {(delay, lam)}")
            gap = -beyond * float(means[at_zero[0]])
            sigma_star, _ = crossing(sigmas, means, beyond)
            if sigma_star is None or gap <= 0 or not (sigmas[sigmas > 0].min() < sigma_star < sigmas.max()):
                continue
            rows.append([1.0, delay, lam, math.log(gap), math.log(kappa), math.log(delta)])
            targets.append(math.log(sigma_star))
    return np.array(rows, dtype=float).reshape(-1, len(FEATURES)), np.array(targets, dtype=float)


def fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if len(y) < MIN_POINTS:
        raise ValueError(f"N3 needs at least {MIN_POINTS} usable training lines; {len(y)} found, so N3 is not formed")
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("the training design matrix is not of full rank (the training settings do not separate kappa, delta and the gap)")
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return beta


def predictions(beta: np.ndarray, settings: list[dict], gaps: dict[tuple, dict[tuple[int, float], float]], beyond: int) -> list[dict]:
    rows = []
    for setting in settings:
        key = tuple(setting[k] for k in SETTING_KEYS)
        for (delay, lam), gap in sorted(gaps[key].items()):
            row = {**dict(zip(SETTING_KEYS, key)), "delay": delay, "lam": lam}
            if gap <= 0:
                rows.append({**row, "sigma_star": None, "sign_at_max_sigma": beyond})
                continue
            x = np.array([1.0, delay, lam, math.log(gap), math.log(key[0]), math.log(key[1])])
            rows.append({**row, "sigma_star": float(math.exp(x @ beta)), "sign_at_max_sigma": beyond})
    return rows


def _map_lines(report: dict, contrast: str, beyond: int, max_sigma: float | None) -> dict[tuple[int, float], tuple[float | None, float]]:
    """(delay, lam) -> (the line's measured crossing on the cut grid, or None when not strictly inside; its noise-free gap)."""
    lines, _ = measured_lines([report], contrast)
    out = {}
    for (_, _, _, delay, lam), (sigmas, values) in lines.items():
        if max_sigma is not None:
            keep = sigmas <= max_sigma
            sigmas, values = sigmas[keep], values[keep]
        means = values.mean(axis=1)
        sigma_star, _ = crossing(sigmas, means, beyond)
        inside = sigma_star is not None and sigmas[sigmas > 0].min() < sigma_star < sigmas.max()
        out[(delay, lam)] = (sigma_star if inside else None, -beyond * float(means[sigmas == 0.0][0]))
    return out


def leave_one_out(maps: list[dict], contrast: str, beyond: int, max_sigma: float | None) -> list[dict]:
    """Per left-out training map: median |log error| of N3 refitted without it, and of N1 and N2 from the base map."""
    out = []
    base_index = next((i for i, m in enumerate(maps) if _setting(m)[:2] == BASE), None)
    for i, held in enumerate(maps):
        others = [m for j, m in enumerate(maps) if j != i]
        kappa, delta, _ = _setting(held)
        lines = _map_lines(held, contrast, beyond, max_sigma)
        entry = {"left_out": [kappa, delta], "lines_scored": 0}
        try:
            beta = fit(*training_points(others, contrast, beyond, max_sigma))
        except ValueError as exc:
            out.append({**entry, "n3": f"not formed: {exc}"})
            continue
        errors = {"N3": [], "N1": [], "N2": []}
        base = _map_lines(maps[base_index], contrast, beyond, max_sigma) if base_index is not None and base_index != i else None
        for (delay, lam), (measured, gap) in lines.items():
            if measured is None or gap <= 0:
                continue
            errors["N3"].append(abs(math.log(math.exp(np.array([1.0, delay, lam, math.log(gap), math.log(kappa), math.log(delta)]) @ beta) / measured)))
            if base is not None and base[(delay, lam)][0] is not None and base[(delay, lam)][1] > 0:
                star, gap_base = base[(delay, lam)]
                errors["N1"].append(abs(math.log(star * math.sqrt(gap / gap_base) / measured)))
                errors["N2"].append(abs(math.log(star * math.sqrt((kappa + delta) / sum(BASE)) / measured)))
        out.append({**entry, "lines_scored": len(errors["N3"]),
                    **{name: (float(np.median(v)) if v else None) for name, v in errors.items()}})  # fmt: skip
    return out


def n3_predictions(maps: list[dict], columns: list[dict], settings: list[dict], contrast: str, beyond: int, max_sigma: float | None) -> dict:
    if any(m["args"].get("tier") != "dev" for m in maps):
        raise ValueError("every training map must be a dev-tier report")
    seeds = {json.dumps(m.get("evaluation_episode_seeds")) for m in maps}
    if len(seeds) != 1:
        raise ValueError("the training maps must share their evaluation episodes")
    trained = [_setting(m) for m in maps]
    if len(set(trained)) != len(trained):
        raise ValueError("two training maps sit at the same setting")
    wanted = [tuple(s[k] for k in SETTING_KEYS) for s in settings]
    if set(trained) & set(wanted):
        raise ValueError(f"a training map sits at a test setting: {sorted(set(trained) & set(wanted))}")
    gaps = {}
    for column in columns:
        key = _setting(column)
        if key in gaps:
            raise ValueError(f"two sigma = 0 columns at the setting {key}")
        gaps[key] = gap_at_zero(column, contrast, beyond)
    if set(gaps) != set(wanted):
        raise ValueError(f"the columns are at {sorted(gaps)}, the settings are {sorted(wanted)}")
    x, y = training_points(maps, contrast, beyond, max_sigma)
    beta = fit(x, y)
    return {"contrast": contrast, "sign_beyond_crossing": beyond, "null": "N3 fitted kappa-aware regression",
            "lines": predictions(beta, settings, gaps, beyond), "coefficients": dict(zip(FEATURES, beta.tolist())), "training_points": int(len(y)),
            "training_settings": [list(s) for s in trained], "fitted_on": maps[0].get("evaluation_episode_seeds"), "max_sigma": max_sigma,
            "leave_one_map_out": leave_one_out(maps, contrast, beyond, max_sigma)}  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs="+", help="dev-tier training maps at spent settings, the base map among them")
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--column", type=Path, action="append", default=[], help="a dev-tier sigma = 0 report at one setting of the settings file")
    parser.add_argument("--contrast", required=True, choices=sorted(CONTRASTS))
    parser.add_argument("--sign-beyond-crossing", type=int, required=True, choices=(1, -1))
    parser.add_argument("--max-sigma", type=float, help="cut each training map to sigma <= this (the test grid's largest sigma)")
    args = parser.parse_args()
    try:
        maps = [json.loads(p.read_text(encoding="utf-8")) for p in args.maps]
        columns = [json.loads(p.read_text(encoding="utf-8")) for p in args.column]
        out = n3_predictions(maps, columns, load_settings(args.settings), args.contrast, args.sign_beyond_crossing, args.max_sigma)
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    out["training_maps"] = [str(p) for p in args.maps]
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
