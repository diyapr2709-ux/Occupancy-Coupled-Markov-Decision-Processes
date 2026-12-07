"""A-acc prediction files and curve table from stage3e5_results.json, by the committed contrast and crossing rules.

    python -I stage3e5_predict.py <stage3e5_results.json> <settings_e5.json> <out dir>

`contrast` and `crossing` are imported by path from predictions/claim-a-2026-11-28/stage3/stage3_predict.py, and only
after its SHA-256 equals the pin recorded in predictions/claim-a-2026-11-29/README.md. Its `place`, whose clamps are
that file's 0.025 and 0.8, is not used, and no module constant is changed: the grid is passed to `contrast` and
`crossing` as an argument.

For every line and every variant of the closure the contrast curve is computed on the half-octave grid:
theory (scale 1); gain x0.6, x0.75, x1.25 and x1.5 (C(0) = -G0 kept, the noise gain scaled); no_fold (the closure
without the folded-variance correction, which stage3e5_compute.py evaluates at every sigma). The crossing of each curve
is then taken on two candidate test grids, the grid cut at 0.8 (12 sigmas) and the full grid to 1.6 (14 sigmas).

Writes into <out dir>:
- stage3e5_table.json: per line, the base setting included, the setting, delay, lam, G0, the grid and every variant's
  curve;
- grid_0.8/ and grid_1.6/: one predictions file per variant in experiments/score_phase_predictions.py's format for the
  14 settings (the base, index 0 of the settings file, is in the table only), and settings.json, the settings file with
  its sigmas cut to that grid.
Prints counts only: per grid and variant, the lines whose crossing is inside, below and above the grid. Every file is
opened with "x", so nothing is overwritten.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREDICT = HERE.parent / "claim-a-2026-11-28" / "stage3" / "stage3_predict.py"
PREDICT_SHA256 = "09163207d3171675b27043bda4b9289f62f36e11dc9e59ae6257647c62a08ef7"
VARIANTS = {"theory": (1.0, False), "gain_x0.6": (0.6, False), "gain_x0.75": (0.75, False), "gain_x1.25": (1.25, False),
            "gain_x1.5": (1.5, False), "no_fold": (1.0, True)}  # fmt: skip
GRIDS = {"grid_0.8": 0.8, "grid_1.6": 1.6}
CONTRAST = "planned_once_minus_greedy"
SETTING_KEYS = ("kappa", "delta", "horizon")


def load_pinned(path: Path, expected: str):
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != expected:
        raise SystemExit(f"{path.name}: SHA-256 {found} is not the pinned {expected}")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, obj) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=1)
        handle.write("\n")


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        raise SystemExit(__doc__)
    results_path, settings_path, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    sp = load_pinned(PREDICT, PREDICT_SHA256)
    recs = json.loads(results_path.read_text(encoding="utf-8"))
    cfg = json.loads(settings_path.read_text(encoding="utf-8"))
    grid = tuple(cfg["sigmas"])
    base = tuple(cfg["base"][k] for k in SETTING_KEYS)
    scored = [tuple(s[k] for k in SETTING_KEYS) for s in cfg["settings"]]
    keys = {(r["kappa"], r["delta"], r["horizon"]) for r in recs}
    if keys != {base, *scored} or len(recs) != (1 + len(scored)) * len(cfg["delays"]) * len(cfg["lams"]):
        raise SystemExit("the results do not hold one record per line of the settings file")
    table = []
    for r in recs:
        curves = {name: sp.contrast(r, scale=scale, nofold=nofold, grid=grid) for name, (scale, nofold) in VARIANTS.items()}
        table.append({"kappa": r["kappa"], "delta": r["delta"], "horizon": r["horizon"], "delay": r["delay"], "lam": r["lam"],
                      "base": (r["kappa"], r["delta"], r["horizon"]) == base, "G0": r["G0"], "sigmas": list(grid), "C": curves})  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "stage3e5_table.json", table)
    for grid_name, cut in GRIDS.items():
        sub = tuple(s for s in grid if s <= cut)
        folder = out / grid_name
        folder.mkdir(exist_ok=False)
        write_json(folder / "settings.json", {**{k: v for k, v in cfg.items() if k != "sigmas"}, "sigmas": list(sub)})
        for name in VARIANTS:
            lines, counts = [], {"inside": 0, "below": 0, "above": 0}
            for row in table:
                if row["base"]:
                    continue
                c, sign = sp.crossing(sub, row["C"][name][: len(sub)])
                counts["inside" if c is not None else ("below" if sign == 1 else "above")] += 1
                lines.append({"kappa": row["kappa"], "delta": row["delta"], "horizon": row["horizon"], "delay": row["delay"], "lam": row["lam"],
                              "sigma_star": None if c is None else round(c, 4), "sign_at_max_sigma": sign})  # fmt: skip
            write_json(folder / f"{name}.json", {"contrast": CONTRAST, "sign_beyond_crossing": 1, "lines": lines})
            print(f"{grid_name} {name}: {len(lines)} lines; crossing inside {counts['inside']}, below {counts['below']}, above {counts['above']}")
    print(f"wrote {out}: table of {len(table)} lines and {len(GRIDS)} x {len(VARIANTS)} predictions files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
