"""The pre-run gate that chooses Claim A's second held-out family. Prints counts and the chosen settings, never a crossing.

    python experiments/claim_a_family_gate.py predictions/claim-a-2026-11-28/stage3/predictions.json \\
        runs/phase/<dev map on the candidate sigma grid>.json experiments/claim_a_candidate_settings_2026-11-28.json

For every candidate setting it builds the theory-free null from the dev map (each dev line's
measured crossing carried unchanged, experiments/null_phase_predictions.py), places the
theory's and the null's crossings on the candidate grid exactly as the scorer does
(score_phase_predictions.line_error, censored to [smallest positive sigma, largest sigma]),
and counts the lines on which they differ by more than the margin log sqrt 2. Those are the
lines on which a held-out measurement can tell the theory from carrying the dev map over.

The rule, fixed on 2026-11-28 before the dev map on the candidate grid existed: the family is
the two candidate settings with the largest counts, ties broken by their order in the
settings file, and the gate passes only if each of the two has at least 15 of its 20 lines
discriminating (30 of 40 together). Otherwise no family is chosen and the second test is not
preregistered. The dev map must be a dev-tier report at the settings file's base instance on
a sigma grid containing the settings file's grid, so that the null resolves crossings the
old 0.1 floor hid.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from null_phase_predictions import load_settings, null_predictions
from score_phase_predictions import line_error

MARGIN = math.log(math.sqrt(2))
PER_SETTING = 15  # of 20 lines
FAMILY_SIZE = 2


def _key(row: dict) -> tuple:
    return (row["kappa"], row["delta"], row["horizon"], row["delay"], row["lam"])


def discriminating_counts(theory: dict, dev_map: dict, spec: dict) -> dict[tuple, tuple[int, int]]:
    """(kappa, delta, horizon) -> (lines where theory and null differ by more than the margin, lines compared)."""
    settings = spec["settings"]
    grid = np.asarray(sorted(spec["sigmas"]), dtype=float)
    measured = {float(r["sigma"]) for r in dev_map["results"]}  # the grid the map actually measured
    if not set(grid.tolist()) <= measured:
        raise ValueError(f"the dev map's sigma grid {sorted(measured)} does not contain the candidate grid {grid.tolist()}")
    if dev_map["args"].get("tier") != "dev":
        raise ValueError("the dev map must be a dev-tier report")
    base = spec["base"]
    inst = dev_map["instance"]
    if (inst["kappa"], inst["delta"], inst["horizon_quarters"]) != (base["kappa"], base["delta"], base["horizon"]):
        raise ValueError(f"the dev map is not at the base setting {base}")
    null = {_key(r): (r["sigma_star"], r["sign_at_max_sigma"]) for r in null_predictions(dev_map, theory["contrast"], theory["sign_beyond_crossing"], settings)["lines"]}
    rows = {_key(r): (r["sigma_star"], r["sign_at_max_sigma"]) for r in theory["lines"]}
    counts = {}
    for s in settings:
        setting = (s["kappa"], s["delta"], s["horizon"])
        keys = [k for k in rows if k[:3] == setting]
        missing = [k for k in keys if k not in null]
        if not keys or missing:
            raise ValueError(f"setting {setting}: {len(keys)} predicted lines, {len(missing)} with no null line")
        differ = sum(line_error(grid, rows[k], null[k], theory["sign_beyond_crossing"]) > MARGIN for k in keys)
        counts[setting] = (int(differ), len(keys))
    return counts


def choose_family(counts: dict[tuple, tuple[int, int]], order: list[tuple]) -> tuple[list[tuple], bool]:
    """The FAMILY_SIZE settings with the largest counts (ties by file order), and whether each reaches PER_SETTING."""
    ranked = sorted(order, key=lambda s: (-counts[s][0], order.index(s)))
    family = ranked[:FAMILY_SIZE]
    return family, all(counts[s][0] >= PER_SETTING for s in family)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("dev_map", type=Path)
    parser.add_argument("settings", type=Path)
    args = parser.parse_args()
    try:
        theory = json.loads(args.predictions.read_text(encoding="utf-8"))
        dev_map = json.loads(args.dev_map.read_text(encoding="utf-8"))
        spec = json.loads(args.settings.read_text(encoding="utf-8"))
        load_settings(args.settings)
        counts = discriminating_counts(theory, dev_map, spec)
    except (KeyError, ValueError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
    order = [(s["kappa"], s["delta"], s["horizon"]) for s in spec["settings"]]
    for setting in order:
        print(f"kappa {setting[0]}, delta {setting[1]}, horizon {setting[2]}: {counts[setting][0]} of {counts[setting][1]} lines discriminating")
    family, ok = choose_family(counts, order)
    print(("GATE PASS" if ok else "GATE FAIL") + f": family {[list(s) for s in family]}, needing {PER_SETTING} of 20 per setting")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
