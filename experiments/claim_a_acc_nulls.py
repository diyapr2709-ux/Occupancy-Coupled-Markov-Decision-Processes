"""The two kappa-aware, closure-free nulls of A-acc (pending/2026-11-30-claim-a-next-test-design.md, E2), in the predictions format.

    python experiments/claim_a_acc_nulls.py n2 runs/phase/<base map>.json settings.json \\
        --contrast planned_once_minus_greedy --sign-beyond-crossing 1 > n2.json
    python experiments/claim_a_acc_nulls.py n1 runs/phase/<base map>.json settings.json \\
        --column runs/phase/<sigma-0 column at setting a>.json --column runs/phase/<... at setting b>.json \\
        --contrast planned_once_minus_greedy --sign-beyond-crossing 1 > n1.json

Both start from the base map's measured crossing sigma*_base of each (delay, lam) line and rescale it; neither uses a
closure or a free parameter. N2, the relaxation-time null: the stationary variance of an Ornstein-Uhlenbeck process at
relaxation rate theta = kappa + delta is proportional to sigma^2 / theta, so equal spread needs sigma proportional to
sqrt(theta), and sigma*_new = sigma*_base sqrt((kappa_new + delta_new) / (kappa_base + delta_base)). It uses no
measurement at the new setting. N1, the noise-free-gap scaling null: with the small-noise form C(sigma) ~ C(0) - a
sigma^2 and the base line's curvature a kept, the crossing scales with the square root of the noise-free gap, sigma*_new
= sigma*_base sqrt(gap_new / gap_base), where gap = -sign_beyond_crossing * mean contrast at sigma = 0, the advantage of
the side that loses beyond the crossing. gap_new comes from a dev-tier sigma = 0 column at the new setting (one report
per setting, matched by its recorded instance), which reveals the gap and nothing about the crossing. A line whose
gap_new <= 0 crosses below the grid (sigma_star null, sign_at_max_sigma = sign beyond). A base line with no crossing
inside the base grid, or with gap_base <= 0, cannot be rescaled: both nulls then carry the base line unchanged, as the
carry-over null does, and the line is listed under `carried`.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from null_phase_predictions import load_settings
from score_phase_predictions import crossing, measured_lines
from sweep_phase_diagram import CONTRASTS

SETTING_KEYS = ("kappa", "delta", "horizon")


def _base_lines(base_map: dict, contrast: str, beyond: int, max_sigma: float | None = None) -> dict[tuple[int, float], dict]:
    """(delay, lam) -> the base line's measured crossing, its sign at the largest sigma and its noise-free gap; with
    max_sigma, the map is first cut to sigma <= max_sigma, so the crossing is the one the test grid would place."""
    lines, _ = measured_lines([base_map], contrast)
    out = {}
    for (_, _, _, delay, lam), (sigmas, values) in sorted(lines.items()):
        if max_sigma is not None:
            keep = sigmas <= max_sigma
            sigmas, values = sigmas[keep], values[keep]
        means = values.mean(axis=1)
        sigma_star, sign = crossing(sigmas, means, beyond)
        at_zero = [float(m) for s, m in zip(sigmas, means) if s == 0.0]
        if len(at_zero) != 1:
            raise ValueError(f"the base map must measure sigma = 0 once on line (delay, lam) = {(delay, lam)}")
        out[(delay, lam)] = {"sigma_star": sigma_star, "sign": sign, "gap": -beyond * at_zero[0]}
    return out


def _setting(report: dict) -> tuple:
    inst = report["instance"]
    return (inst["kappa"], inst["delta"], inst["horizon_quarters"])


def _check_base(base_map: dict) -> None:
    if base_map["args"].get("tier") != "dev":
        raise ValueError("the base map must be a dev-tier report")


def _rows(base: dict, settings: list[dict], placement, beyond: int, carried: list) -> list[dict]:
    """One predictions row per setting and base line.

    placement(setting, line_key, line) returns the factor that rescales sigma*_base, "below" for a line that crosses
    below the grid, or None for a line that cannot be rescaled and is carried unchanged.
    """
    rows = []
    for setting in settings:
        key = tuple(setting[k] for k in SETTING_KEYS)
        for (delay, lam), line in sorted(base.items()):
            scale = None if line["sigma_star"] is None else placement(key, (delay, lam), line)
            row = {**dict(zip(SETTING_KEYS, key)), "delay": delay, "lam": lam}
            if scale is None:
                carried.append(dict(row))
                rows.append({**row, "sigma_star": line["sigma_star"], "sign_at_max_sigma": line["sign"]})
            elif scale == "below":
                rows.append({**row, "sigma_star": None, "sign_at_max_sigma": beyond})
            else:
                rows.append({**row, "sigma_star": line["sigma_star"] * scale, "sign_at_max_sigma": line["sign"]})
    return rows


def n2_predictions(base_map: dict, contrast: str, beyond: int, settings: list[dict], max_sigma: float | None = None) -> dict:
    """The relaxation-time null: sigma*_base scaled by sqrt((kappa + delta) / (kappa_base + delta_base))."""
    _check_base(base_map)
    base = _base_lines(base_map, contrast, beyond, max_sigma)
    kappa_base, delta_base, _ = _setting(base_map)
    carried: list[dict] = []
    rows = _rows(base, settings, lambda key, _line_key, _line: math.sqrt((key[0] + key[1]) / (kappa_base + delta_base)), beyond, carried)
    return {"contrast": contrast, "sign_beyond_crossing": beyond, "null": "N2 relaxation time", "lines": rows, "carried": carried,
            "base_setting": dict(zip(SETTING_KEYS, _setting(base_map))), "fitted_on": base_map.get("evaluation_episode_seeds")}  # fmt: skip


def gap_at_zero(column: dict, contrast: str, beyond: int) -> dict[tuple[int, float], float]:
    """(delay, lam) -> the noise-free gap measured by a dev-tier sigma = 0 column; only its sigma = 0 cells are read."""
    if column["args"].get("tier") != "dev":
        raise ValueError("every sigma = 0 column must be a dev-tier report")
    lines, _ = measured_lines([column], contrast)
    gaps = {}
    for (_, _, _, delay, lam), (sigmas, values) in lines.items():
        at_zero = [i for i, s in enumerate(sigmas) if s == 0.0]
        if len(at_zero) != 1:
            raise ValueError(f"the column at {_setting(column)} must measure sigma = 0 once on line (delay, lam) = {(delay, lam)}")
        gaps[(delay, lam)] = -beyond * float(values[at_zero[0]].mean())
    return gaps


def n1_predictions(base_map: dict, columns: list[dict], contrast: str, beyond: int, settings: list[dict], max_sigma: float | None = None) -> dict:
    """The noise-free-gap null: sigma*_base scaled by sqrt(gap_new / gap_base), gap_new from the setting's sigma = 0 column."""
    _check_base(base_map)
    base = _base_lines(base_map, contrast, beyond, max_sigma)
    by_setting = {}
    for column in columns:
        key = _setting(column)
        if key in by_setting:
            raise ValueError(f"two sigma = 0 columns at the setting {key}")
        by_setting[key] = gap_at_zero(column, contrast, beyond)
    wanted = {tuple(s[k] for k in SETTING_KEYS) for s in settings}
    if wanted != set(by_setting):
        raise ValueError(f"the columns are at {sorted(by_setting)}, the settings are {sorted(wanted)}")
    for key, gaps in by_setting.items():
        if set(gaps) != set(base):
            raise ValueError(f"the column at {key} does not measure the base map's (delay, lam) lines")

    def placement(key, line_key, line):
        if line["gap"] <= 0:
            return None
        gap_new = by_setting[key][line_key]
        return "below" if gap_new <= 0 else math.sqrt(gap_new / line["gap"])

    carried: list[dict] = []
    rows = _rows(base, settings, placement, beyond, carried)
    return {"contrast": contrast, "sign_beyond_crossing": beyond, "null": "N1 noise-free gap", "lines": rows, "carried": carried,
            "base_setting": dict(zip(SETTING_KEYS, _setting(base_map))), "fitted_on": base_map.get("evaluation_episode_seeds"),
            "columns": {json.dumps(list(k)): c.get("evaluation_episode_seeds") for k, c in zip(by_setting, columns)}}  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("null", choices=("n1", "n2"))
    parser.add_argument("base_map", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("--column", type=Path, action="append", default=[], help="n1 only: a dev-tier sigma = 0 report at one new setting")
    parser.add_argument("--contrast", required=True, choices=sorted(CONTRASTS))
    parser.add_argument("--sign-beyond-crossing", type=int, required=True, choices=(1, -1))
    parser.add_argument("--max-sigma", type=float, help="cut the base map to sigma <= this before its crossings are taken (the test grid's largest sigma)")
    args = parser.parse_args()
    base_map = json.loads(args.base_map.read_text(encoding="utf-8"))
    try:
        settings = load_settings(args.settings)
        if args.null == "n2":
            if args.column:
                raise ValueError("n2 takes no --column")
            out = n2_predictions(base_map, args.contrast, args.sign_beyond_crossing, settings, args.max_sigma)
        else:
            if not args.column:
                raise ValueError("n1 needs one --column per setting")
            columns = [json.loads(p.read_text(encoding="utf-8")) for p in args.column]
            out = n1_predictions(base_map, columns, args.contrast, args.sign_beyond_crossing, settings, args.max_sigma)
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
