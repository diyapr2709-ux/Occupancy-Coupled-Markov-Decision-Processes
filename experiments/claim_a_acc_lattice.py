"""A-acc's committed-lattice draw (pending/2026-11-30-claim-a-next-test-design.md, E4): the unspent settings in a seeded order.

    python experiments/claim_a_acc_lattice.py --seed 20261205 --out runs/claim_a_acc_design

The lattice is claim_a_candidate_lattice's whole-octave lattice, kappa in {0.05, 0.1, 0.2, 0.4, 0.8} x delta in {0.0125,
0.025, 0.05, 0.1, 0.2} at horizon 40. A setting is spent if any file under runs/phase/ (reports and launch records) or
runs/claim_a/ names its (kappa, delta) at any horizon, or if it lies within a factor sqrt 2 in both rates of such a
setting (the 2026-11-29 neighbour rule). Only setting identifiers are read: a report's `instance`, a launch record's
`args` (null rates are the environment's defaults) and, in every other file, the kappa, delta and horizon keys of any
object that carries them. No other value is read, kept or printed. The unspent settings are permuted by
numpy.random.default_rng(seed); the draw is the first DRAW settings of the permutation that pass the pre-launch gate
(experiments/claim_a_acc_power.py), the rest being the skip order. The output is a settings file (load_settings reads
its `settings`) with the E5 sigma grid, the base map's lines and class sizes, the exclusions and their sources.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from claim_a_acc_grid import SIGMA_GRID
from claim_a_candidate_lattice import DELTAS, HORIZON, KAPPAS, near
from ocmdp.envs.toy import ToyConfig

ROOT = Path(__file__).resolve().parents[1]
DRAW = 4
DEFAULT_RATES = (ToyConfig.kappa, ToyConfig.delta)
BASE = {"kappa": 0.1, "delta": 0.05, "horizon": HORIZON}
DELAYS = (0, 1, 2, 4, 8)
LAMS = (0.0, 0.5, 0.8, 0.95)
CLASS_SIZES = (2, 2)


def settings_in(obj) -> set[tuple]:
    """Every (kappa, delta, horizon) named by objects in a JSON value that carry kappa, delta and a horizon key."""
    found = set()
    if isinstance(obj, dict):
        horizon = obj.get("horizon", obj.get("horizon_quarters"))
        if "kappa" in obj and "delta" in obj and horizon is not None and all(isinstance(obj[k], (int, float)) for k in ("kappa", "delta")):
            found.add((float(obj["kappa"]), float(obj["delta"]), int(horizon)))
        for value in obj.values():
            found |= settings_in(value)
    elif isinstance(obj, list):
        for value in obj:
            found |= settings_in(value)
    return found


def used_settings(path: Path) -> set[tuple]:
    """The settings one file under runs/ names, from its identifiers only."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "instance" in data and "results" in data:  # a phase report: its instance is the config header
        inst = data["instance"]
        return {(float(inst["kappa"]), float(inst["delta"]), int(inst["horizon_quarters"]))}
    if isinstance(data, dict) and "args" in data and "instance" not in data:  # a launch record: null rates are the defaults
        args = data["args"]
        kappa = DEFAULT_RATES[0] if args.get("kappa") is None else args["kappa"]
        delta = DEFAULT_RATES[1] if args.get("delta") is None else args["delta"]
        return {(float(kappa), float(delta), int(args["horizon"]))}
    return settings_in(data)


def spent(runs: Path) -> dict[tuple, list[str]]:
    """(kappa, delta, horizon) -> the files under runs/phase and runs/claim_a that name it, as paths relative to the repository."""
    out: dict[tuple, list[str]] = {}
    for folder in ("phase", "claim_a"):
        for path in sorted((runs / folder).rglob("*.json")):
            for setting in sorted(used_settings(path)):
                out.setdefault(setting, []).append(path.relative_to(runs.parent).as_posix())
    return out


def exclusions(used: dict[tuple, list[str]]) -> dict[tuple, dict]:
    """Lattice settings that are spent or within a factor sqrt 2 in both rates of a spent one, with the reason."""
    out = {}
    for kappa in KAPPAS:
        for delta in DELTAS:
            reasons = [{"used": list(s), "neighbour": not (s[0] == kappa and s[1] == delta), "files": files}
                       for s, files in sorted(used.items()) if near(kappa, s[0]) and near(delta, s[1])]  # fmt: skip
            if reasons:
                out[(kappa, delta, HORIZON)] = {"setting": {"kappa": kappa, "delta": delta, "horizon": HORIZON}, "reasons": reasons}
    return out


def unspent(excluded: dict[tuple, dict]) -> list[dict]:
    return [{"kappa": k, "delta": d, "horizon": HORIZON} for k in KAPPAS for d in DELTAS if (k, d, HORIZON) not in excluded]


def permutation(remaining: list[dict], seed: int) -> list[dict]:
    order = np.random.default_rng(seed).permutation(len(remaining))
    return [remaining[i] for i in order]


def spec(seed: int, runs: Path) -> dict:
    used = spent(runs)
    excluded = exclusions(used)
    remaining = unspent(excluded)
    return {
        "fixed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule": ("the whole-octave lattice kappa in {0.05, 0.1, 0.2, 0.4, 0.8} x delta in {0.0125, 0.025, 0.05, 0.1, 0.2} at horizon 40, minus "
                 "every setting whose (kappa, delta) any file under runs/phase/ or runs/claim_a/ names at any horizon and every lattice "
                 "setting within a factor sqrt 2 in both rates of one; permuted by numpy.random.default_rng(seed); the draw is the first "
                 f"{DRAW} settings in this order that pass experiments/claim_a_acc_power.py's gate, the rest being the skip order"),
        "seed": seed,
        "draw_size": DRAW,
        "base": BASE,
        "settings": permutation(remaining, seed),
        "unspent_ascending": remaining,
        "excluded": [excluded[k] for k in sorted(excluded)],
        "class_sizes": list(CLASS_SIZES),
        "delays": list(DELAYS),
        "lams": list(LAMS),
        "sigmas": list(SIGMA_GRID),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, help="the committed permutation seed")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs", help="the runs directory whose phase/ and claim_a/ files spend settings")
    parser.add_argument("--out", type=Path, help="directory for the output file lattice_seed<seed>.json; stdout when omitted")
    args = parser.parse_args()
    text = json.dumps(spec(args.seed, args.runs), indent=1) + "\n"
    if args.out is None:
        sys.stdout.write(text)
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"lattice_seed{args.seed}.json"
    with path.open("x", encoding="utf-8") as handle:  # refuses to overwrite: nothing under runs/ is rewritten
        handle.write(text)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
