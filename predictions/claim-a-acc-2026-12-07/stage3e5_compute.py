"""Stage 3 on the A-acc half-octave grid: the committed closure, imported unchanged, evaluated at more sigmas.

    python -I stage3e5_compute.py settings <lattice_seed*.json> <settings_e5.json>
    python -I stage3e5_compute.py regress <claim_a_candidate_settings_2026-11-29.json> <2026-11-29 SHA256SUMS> <scratch dir> [i ...]
    python -I stage3e5_compute.py compute <settings_e5.json> <parts/results_i.json> <i>
    python -I stage3e5_compute.py concat <parts dir> <count> <stage3e5_results.json>

The closure is predictions/claim-a-2026-11-28/stage3/stage3_compute.py. It is loaded by path, and only after its SHA-256
equals the pin recorded in predictions/claim-a-2026-11-29/README.md; none of its functions or constants is changed.
This file repeats only that script's command-line loop, with the two evaluation grids as arguments instead of the
literals SIG and NOFOLD, so that the record of every line is built and written exactly as the committed loop builds it.

`settings` writes the settings file of the run: the base and the 14 unspent lattice settings in the lattice file's
ascending order (so nothing here depends on any permutation), its delays, lams and class sizes, and the half-octave
grid. It reads only those identifiers from the lattice file.

`regress` proves the import route reproduces the committed outputs: for each of the 19 settings of the 2026-11-29
candidate file it runs the loop with the committed grids, SIG = (0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8) and
NOFOLD = (0.2, 0.4, 0.8), and compares the SHA-256 of the bytes it would write with the parts/results_i.json line of the
2026-11-29 SHA256SUMS (all 19 indices, or those given). It prints one PASS or FAIL per index and never a value.

`compute` evaluates setting i of the settings file with the folded closure and the unfolded closure (fold=False) at
every positive sigma of the file. The committed run computed the unfolded closure only at 0.2, 0.4 and 0.8, and
stage3_predict.contrast then used the folded value at every other sigma; here the no-fold curve is unfolded at every
sigma. `concat` joins parts/results_0..count-1.json in index order, as the 2026-11-29 run joined its parts.

Reads no measured map and makes no random draw. Every output file is opened with "x", so nothing is overwritten.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE3 = HERE.parent / "claim-a-2026-11-28" / "stage3"
COMPUTE_SHA256 = "b977fb336d434916eeb64bc8c7549878b4487a0e8dff61d810650d2391b4d240"
COMMITTED_SIG = (0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8)
COMMITTED_NOFOLD = (0.2, 0.4, 0.8)
FLOOR, STEPS = 0.025, 12  # the A-acc grid: 0 and 0.025 x 2^(k/2), k = 0..12, rounded to three decimals


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pinned(path: Path, expected: str):
    """The module at `path`, loaded only if its SHA-256 is `expected`."""
    found = sha256(path)
    if found != expected:
        raise SystemExit(f"{path.name}: SHA-256 {found} is not the pinned {expected}")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def half_octave_grid() -> list[float]:
    return [0.0, *(round(FLOOR * 2.0 ** (0.5 * k), 3) for k in range(STEPS + 1))]


def records(s3, cfg: dict, index: int, sig, nofold) -> list[dict]:
    """The committed loop of stage3_compute.py for one setting, with the evaluation grids as arguments."""
    r1, r2, m0 = s3.starts()
    st = ([cfg["base"]] + cfg["settings"])[index]
    kappa, delta, H = st["kappa"], st["delta"], int(st["horizon"])
    out = []
    for delay in cfg["delays"]:
        for lam in cfg["lams"]:
            fg0, gs = s3.greedy_det(r1, r2, m0, kappa, delta, lam, delay, H)
            fp, frot = s3.plan(r1, r2, m0, kappa, delta, lam, delay, gs, H)
            fg = {s: s3.np.array([s3.greedy_closure((a, b), c, kappa, delta, lam, delay, s, H) for a, b, c in zip(r1, r2, m0)]) for s in sig}
            fg_nofold = {s: s3.np.array([s3.greedy_closure((a, b), c, kappa, delta, lam, delay, s, H, fold=False) for a, b, c in zip(r1, r2, m0)]) for s in nofold}
            rec = {"kappa": kappa, "delta": delta, "horizon": H, "delay": delay, "lam": lam,
                   "F_plan": float(fp.mean()), "F_best_rotation": float(frot.mean()), "F_greedy0": float(fg0.mean()),
                   "G0": float((fg0 - fp).mean()), "G0_min": float((fg0 - fp).min()), "G0_max": float((fg0 - fp).max()),
                   "F_greedy": {str(s): float(fg[s].mean()) for s in sig},
                   "F_greedy_nofold": {str(s): float(fg_nofold[s].mean()) for s in nofold}}  # fmt: skip
            out.append(rec)
            print(f"{kappa} {delta} H{H} {delay} {lam:4.2f} done", flush=True)
    return out


def encoded(recs: list[dict]) -> bytes:
    """The bytes the committed loop leaves in its output file: json.dump with indent 1, no trailing newline."""
    return json.dumps(recs, indent=1).encode("utf-8")


def write_new(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)


def cmd_settings(lattice_path: Path, out: Path) -> int:
    lattice = json.loads(lattice_path.read_text(encoding="utf-8"))
    cfg = {"fixed": "2026-12-07, from the identifiers of the lattice file named in `source`; no measured map read",
           "source": {"lattice": lattice_path.name, "lattice_sha256": sha256(lattice_path)},
           "base": lattice["base"], "settings": lattice["unspent_ascending"], "class_sizes": lattice["class_sizes"],
           "delays": lattice["delays"], "lams": lattice["lams"], "sigmas": half_octave_grid()}  # fmt: skip
    if cfg["sigmas"] != lattice["sigmas"]:
        raise SystemExit("the lattice file's grid is not the half-octave grid")
    write_new(out, (json.dumps(cfg, indent=1) + "\n").encode("utf-8"))
    print(f"wrote {out}: base and {len(cfg['settings'])} settings, {len(cfg['sigmas'])} sigmas")
    return 0


def cmd_regress(s3, settings_path: Path, sums_path: Path, scratch: Path, indices: list[int]) -> int:
    cfg = json.loads(settings_path.read_text(encoding="utf-8"))
    pins = dict(reversed(line.split(maxsplit=1)) for line in sums_path.read_text(encoding="utf-8").splitlines() if line.strip())
    indices = indices or list(range(1 + len(cfg["settings"])))
    failures = 0
    for i in indices:
        data = encoded(records(s3, cfg, i, COMMITTED_SIG, COMMITTED_NOFOLD))
        write_new(scratch / f"results_{i}.json", data)
        ok = hashlib.sha256(data).hexdigest() == pins.get(f"parts/results_{i}.json")
        failures += not ok
        print(f"REGRESS index {i}: {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"REGRESS {'PASS' if failures == 0 else 'FAIL'}: {len(indices) - failures} of {len(indices)} committed outputs reproduced byte for byte")
    return 0 if failures == 0 else 1


def cmd_compute(s3, settings_path: Path, out: Path, index: int) -> int:
    cfg = json.loads(settings_path.read_text(encoding="utf-8"))
    sig = tuple(s for s in cfg["sigmas"] if s > 0)
    print("quadratic-correction check", s3.check_closure_quadratic(), flush=True)
    write_new(out, encoded(records(s3, cfg, index, sig, sig)))
    print("wrote", out)
    return 0


def cmd_concat(parts: Path, count: int, out: Path) -> int:
    recs = []
    for i in range(count):
        recs += json.loads((parts / f"results_{i}.json").read_text(encoding="utf-8"))
    write_new(out, encoded(recs))
    print(f"wrote {out}: {len(recs)} records from {count} parts")
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        raise SystemExit(__doc__)
    command, args = argv[0], argv[1:]
    if command == "settings":
        return cmd_settings(Path(args[0]), Path(args[1]))
    if command == "concat":
        return cmd_concat(Path(args[0]), int(args[1]), Path(args[2]))
    s3 = load_pinned(STAGE3 / "stage3_compute.py", COMPUTE_SHA256)
    if command == "regress":
        return cmd_regress(s3, Path(args[0]), Path(args[1]), Path(args[2]), [int(a) for a in args[3:]])
    if command == "compute":
        return cmd_compute(s3, Path(args[0]), Path(args[1]), int(args[2]))
    raise SystemExit(f"unknown command {command!r}\n{__doc__}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
