"""A-acc's planning gate (arena/2026-12-07-claim-a-next-outcome.md, Q1, Q6, Q7): joint gates on random prefixes of the
unspent lattice, simulated before any draw seed exists, to fix the episode count n and the number of settings k.

    python experiments/claim_a_acc_prefix_gate.py plan predictions/claim-a-acc-2026-12-07/stage3e5_table.json \\
        predictions/claim-a-acc-2026-12-07/grid_0.8/settings.json runs/phase/<dev base map>.json --out runs/claim_a_acc_design
    python experiments/claim_a_acc_prefix_gate.py calibrate <the same three inputs> --plan <plan file> --out runs/claim_a_acc_design
    python experiments/claim_a_acc_prefix_gate.py oc <the same three inputs> --plan <plan file> --out runs/claim_a_acc_design

The rule simulated is experiments/claim_a_acc_score.py's: the theory passes if, for every rule comparator c, the 97.5th
percentile of the bootstrap distribution of D_c = median over the population of e_theory - e_c lies below 0, the
population being the lines the theory and every rule comparator place strictly inside the test grid. R4 is the rule
{gain_x0.75, gain_x1.25, N1, N2}; R5 adds no_fold. The pass share at the 98.75th percentile (one-sided 0.0125) is
recorded beside it.

`plan`. The 14 settings of the settings file are permuted PREFIXES times with numpy.random.default_rng(PLANNING_SEED);
a design (n, k) is gated on the first k settings of each permutation. For each rung of LADDER in order, then n = 400
with k = 7..14 for the owner's cost cap, a prefix passes if every bar holds under every noise model and both
anchorings: power, the R4 pass share with the theory's curve true, at least POWER; severity, the R4 pass share at most
1 - SEVERITY with the gain x0.75 curve true, the gain x1.25 curve true, the N1-true curve and the N2-true curve (the
theory's curve shifted in log sigma so that its crossing is that null's noise-free placement, N1 at the true noise-free
gap). The first rung at which at least SHARE of the prefixes pass is the design. A rung is abandoned as soon as more than
(1 - SHARE) x PREFIXES of its prefixes have failed, since it can then no longer reach SHARE. At the design, the no-fold
rule of Q1 is evaluated on the same prefixes: R5's pass share with the theory true at least POWER and with the pure
no-fold curve true at most 1 - SEVERITY, under every model and anchoring, in at least SHARE of the prefixes.

Each (prefix, world, noise model, anchoring) runs BATCH data sets at a time, up to MAX_DATASETS, and stops once the
exact 95% interval of every share it tracks lies on one side of its bar; an unresolved share is read at its point
value. A prefix stops at its first failed bar, theory worlds first. Data sets of one prefix and noise model come from
the stream (SEED, DATA_STREAM, prefix, n, model), the same in every world and anchoring, so worlds differ only in their
true curves. Inner resamples are the first RESAMPLES of the test's draws (claim_a2_score.draws, seed 0).

The worlds. A line's true contrast curve is the stage-3 closure's (stage3e5_table.json, computed on the half-octave
grid, never interpolated) or one of its variants. The predictors: the theory and the closure variants are the crossings
of their own curves; N1 and N2 follow experiments/claim_a_acc_nulls.py's rules from a base map at (kappa, delta) =
(0.1, 0.05), with N1's gap at the new setting the true noise-free gap plus the noise of a BASE_EPISODES-episode dev
sigma = 0 column. Anchorings: "measured", the base crossings and gaps of the dev base map given (fixed); "coherent", a
base map simulated per data set from the closure's own base-setting curve with BASE_EPISODES episodes of the same noise
model, so that a true closure is true at the base too.

Noise models, all from the dev base map: "gauss", Gaussian at each (delay, lam) line's per-episode SD, interpolated
linearly in log sigma onto the grid, with a common per-episode component of correlation rho, the map's mean
off-diagonal residual correlation; "corner", the same with every SD x CORNER_SPREAD and rho x CORNER_RHO; "empirical",
whole episodes of the map's residual vectors (interpolated linearly in log sigma onto the grid) resampled with
replacement, the same episodes for every line, which keeps the map's full cross-cell correlation and its tails. Lines at
different settings with the same (delay, lam) draw the same residuals in "empirical" (the test's settings share their
episodes) and a correlation rho in the Gaussian models; the two bracket the cross-setting correlation.

`calibrate`. The known-effect calibration of experiments/claim_a_acc_calibration.py on the design's first
CALIBRATION_PREFIXES planning prefixes, CALIBRATION_DATASETS data sets each, under every noise model: the theory true; P
= the theory's placements x 1.25, Q = / 1.25; coverage of log 1.25 by E_P's 95% interval, one-sided coverage of D = E_T -
E_P, size P against Q in both orders, rejection T against P, bias of the point E_P.

`oc`. Descriptive: the R4 pass share at the design when the truth is the closure with its noise gain x s, for s in
OC_GAINS, and when each line's true crossing is the theory's moved by an independent normal log error of SD tau, for
tau in OC_TAUS; OC_PREFIXES prefixes, OC_DATASETS data sets each, model "gauss", anchoring "measured".

Reads the stage-3 table, the settings file and one dev base map, and refuses any map that is not dev tier or whose name
starts with phase_20261126_. Reads no file under runs/claim_a/. Prints and writes shares, counts, intervals and hashes,
never a crossing.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from claim_a_acc_power import BEYOND, CONTRAST, base_crossings, clopper_pearson, residual_correlation, shifted_curve, variant_curve
from claim_a_acc_score import errors
from claim_a_power import placed_prediction, placements, resample_counts
from score_phase_predictions import _percentiles, crossing, measured_lines

RULE4 = ("gain_x0.75", "gain_x1.25", "N1", "N2")
RULE5 = (*RULE4, "no_fold")
VARIANTS = ("theory", "gain_x0.75", "gain_x1.25", "no_fold")
LEVELS = {"0.025": 97.5, "0.0125": 98.75}
LADDER = ((200, 4), (300, 4), (400, 4), (400, 5), (400, 6))
BEYOND_LADDER = tuple((400, k) for k in range(7, 15))
PREFIXES = 200
PLANNING_SEED = 0
SHARE = 0.9
POWER = 0.80
SEVERITY = 0.80
BATCH = 25
MAX_DATASETS = 200
RESAMPLES = 1000
BOOT_SEED = 0
SEED = 0
DATA_STREAM = 2
BASE_EPISODES = 40
BASE_SETTING = (0.1, 0.05)
CORNER_SPREAD, CORNER_RHO = 1.5, 2.0
MODELS = ("corner", "empirical", "gauss")
ANCHORINGS = ("measured", "coherent")
SEVERITY_WORLDS = ("gain_x0.75", "gain_x1.25", "N1_true", "N2_true")
PLANTED = math.log(1.25)
CALIBRATION_PREFIXES, CALIBRATION_DATASETS, CALIBRATION_RESAMPLES = 20, 50, 2000
OC_GAINS = (0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25)
OC_TAUS = (0.05, 0.1, 0.2)
OC_PREFIXES, OC_DATASETS = 20, 25
SETTING_KEYS = ("kappa", "delta", "horizon")

_W: dict = {}  # the loaded inputs, set once per process by _init


# ---------------------------------------------------------------- inputs


def log_sigma_interp(grid_to: np.ndarray, grid_from: np.ndarray, values: np.ndarray) -> np.ndarray:
    """values (..., len(grid_from)) onto grid_to: sigma 0 kept, positive sigmas linear in log sigma, held beyond the ends."""
    if grid_from[0] != 0.0 or grid_to[0] != 0.0:
        raise ValueError("both grids must start at 0")
    x, t = np.log(grid_from[1:]), np.log(grid_to[1:])
    flat = values.reshape(-1, values.shape[-1])
    out = np.stack([np.concatenate([[row[0]], np.interp(t, x, row[1:])]) for row in flat])
    return out.reshape(*values.shape[:-1], len(grid_to))


def load_inputs(table_path: Path, settings_path: Path, map_path: Path) -> dict:
    if map_path.name.startswith("phase_20261126_"):
        raise ValueError("no value of runs/phase/phase_20261126_* is read by a session that decides anything about Claim A")
    base_map = json.loads(map_path.read_text(encoding="utf-8"))
    if base_map["args"].get("tier") != "dev":
        raise ValueError("the base map must be a dev-tier report")
    inst = base_map["instance"]
    if (inst["kappa"], inst["delta"]) != BASE_SETTING:
        raise ValueError(f"the base map is not at (kappa, delta) = {BASE_SETTING}")
    cfg = json.loads(settings_path.read_text(encoding="utf-8"))
    grid = np.asarray(cfg["sigmas"], dtype=float)
    settings = [tuple(s[k] for k in SETTING_KEYS) for s in cfg["settings"]]
    table = json.loads(table_path.read_text(encoding="utf-8"))
    rows = {(r["kappa"], r["delta"], r["horizon"], r["delay"], r["lam"]): r for r in table}
    pairs = [(d, lam) for d in cfg["delays"] for lam in cfg["lams"]]
    if any(not np.allclose(r["sigmas"][: len(grid)], grid) for r in table):
        raise ValueError("the table's grid does not start with the settings file's grid")
    base_lines, _ = measured_lines([base_map], CONTRAST)
    by_pair = {k[3:]: v for k, v in base_lines.items()}
    if sorted(by_pair) != sorted(pairs):
        raise ValueError("the base map's (delay, lam) lines are not the settings file's")
    map_sigmas = by_pair[pairs[0]][0]
    sd = np.stack([log_sigma_interp(grid, map_sigmas, by_pair[p][1].std(axis=1, ddof=1)) for p in pairs])  # (pairs, S)
    residuals = np.stack([log_sigma_interp(grid, map_sigmas, (by_pair[p][1] - by_pair[p][1].mean(axis=1, keepdims=True)).T) for p in pairs])  # (pairs, E, S)
    measured = base_crossings(base_lines, BEYOND)
    horizon = settings[0][2]
    base_rows = [rows[(*BASE_SETTING, horizon, *p)] for p in pairs]
    base_theory = np.array([r["C"]["theory"][: len(grid)] for r in base_rows])
    coherent = {}
    for p, r, curve in zip(pairs, base_rows, base_theory):
        sigma_star, sign = crossing(grid, curve, BEYOND)
        coherent[p] = {"sigma_star": sigma_star, "sign": sign, "gap": float(r["G0"]), "gap_sd": measured[p]["gap_sd"]}
    curves, placed, gap0 = {}, {}, {}
    for s in settings:
        for p in pairs:
            row = rows[(*s, *p)]
            curves[(s, p)] = {v: np.asarray(row["C"][v][: len(grid)], dtype=float) for v in VARIANTS}
            placed[(s, p)] = {v: placed_prediction(grid, crossing(grid, curves[(s, p)][v], BEYOND), BEYOND) for v in VARIANTS}
            gap0[(s, p)] = float(row["G0"])
    return {"grid": grid, "settings": settings, "pairs": pairs, "sd": sd, "residuals": residuals, "rho": residual_correlation(base_lines),
            "anchors": {"measured": measured, "coherent": coherent}, "base_theory": base_theory, "curves": curves, "placed": placed,
            "gap0": gap0, "map_sha256": _sha256(map_path)}  # fmt: skip


def _init(table_path: str, settings_path: str, map_path: str) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    _W.clear()
    _W.update(load_inputs(Path(table_path), Path(settings_path), Path(map_path)))
    _W["counts"] = {}


def _counts(n: int, resamples: int) -> np.ndarray:
    key = (n, resamples)
    if key not in _W["counts"]:
        _W["counts"][key] = resample_counts(n, resamples, BOOT_SEED)
    return _W["counts"][key]


# ---------------------------------------------------------------- nulls


def null_prediction(name: str, base: dict, setting: tuple, gap_new: float) -> tuple[float | None, int]:
    """claim_a_acc_nulls' N1 or N2 for one line from its base line's crossing, sign and gap."""
    if base["sigma_star"] is None:
        return (None, base["sign"])
    if name == "N2":
        return (base["sigma_star"] * math.sqrt((setting[0] + setting[1]) / sum(BASE_SETTING)), base["sign"])
    if base["gap"] <= 0:
        return (base["sigma_star"], base["sign"])
    if gap_new <= 0:
        return (None, BEYOND)
    return (base["sigma_star"] * math.sqrt(gap_new / base["gap"]), base["sign"])


def null_placed(name: str, lines: list[tuple], anchor: dict, gaps_new: np.ndarray) -> np.ndarray:
    grid = _W["grid"]
    return np.array([placed_prediction(grid, null_prediction(name, anchor[p], s, g), BEYOND) for (s, p), g in zip(lines, gaps_new)])


def simulated_anchor(rng: np.random.Generator, model: str) -> dict:
    """A coherent base map: the closure's base curves plus BASE_EPISODES episodes of the model's noise, and its crossings and gaps."""
    pairs, grid = _W["pairs"], _W["grid"]
    noise = draw_noise(rng, model, np.arange(len(pairs)), BASE_EPISODES)
    means = _W["base_theory"] + noise.mean(axis=2)
    out = {}
    for i, p in enumerate(pairs):
        sigma_star, sign = crossing(grid, means[i], BEYOND)
        out[p] = {"sigma_star": sigma_star, "sign": sign, "gap": -BEYOND * float(means[i, 0]), "gap_sd": _W["anchors"]["coherent"][p]["gap_sd"]}
    return out


# ---------------------------------------------------------------- noise and worlds


def draw_noise(rng: np.random.Generator, model: str, pair_index: np.ndarray, n: int) -> np.ndarray:
    """(lines, sigmas, n) noise for lines whose base (delay, lam) pairs are pair_index."""
    if model == "empirical":
        res = _W["residuals"][pair_index]  # (lines, E, S)
        idx = rng.integers(0, res.shape[1], n)
        return res[:, idx, :].transpose(0, 2, 1)
    rho = min(1.0, max(0.0, (CORNER_RHO if model == "corner" else 1.0) * _W["rho"]))  # a common factor carries no negative correlation
    spread = CORNER_SPREAD if model == "corner" else 1.0
    sd = spread * _W["sd"][pair_index]
    common = rng.standard_normal(n)
    own = rng.standard_normal((*sd.shape, n))
    return sd[..., None] * (math.sqrt(rho) * common + math.sqrt(1.0 - rho) * own)


def gap_noise_scale(model: str) -> float:
    return CORNER_SPREAD if model == "corner" else 1.0


def true_curves(world: str, lines: list[tuple], anchoring: str) -> np.ndarray:
    """(lines, sigmas) true contrast curves of a world."""
    grid, out = _W["grid"], []
    anchor = _W["anchors"][anchoring]
    for s, p in lines:
        c = _W["curves"][(s, p)]
        if world in ("theory", "gain_x0.75", "gain_x1.25", "no_fold"):
            out.append(c[world])
        elif world.startswith("gain_s"):
            out.append(variant_curve(c["theory"], _W["gap0"][(s, p)], float(world[6:])))
        elif world in ("N1_true", "N2_true"):
            theory_at, _ = crossing(grid, c["theory"], BEYOND)
            target = placed_prediction(grid, null_prediction(world[:2], anchor[p], s, _W["gap0"][(s, p)]), BEYOND)
            out.append(c["theory"] if theory_at is None else shifted_curve(grid, c["theory"], target / _W["placed"][(s, p)]["theory"]))
        else:
            raise ValueError(f"unknown world {world!r}")
    return np.stack(out)


def shifted_world(lines: list[tuple], shifts: np.ndarray) -> np.ndarray:
    """The theory's curves with each line's crossing moved by the factor exp(shift)."""
    grid = _W["grid"]
    out = []
    for (s, p), shift in zip(lines, shifts):
        c = _W["curves"][(s, p)]["theory"]
        out.append(c if crossing(grid, c, BEYOND)[0] is None else shifted_curve(grid, c, math.exp(shift)))
    return np.stack(out)


# ---------------------------------------------------------------- one data set


def beaten(values: np.ndarray, counts: np.ndarray, placed: dict[str, np.ndarray], names: tuple[str, ...]) -> dict | None:
    """For one data set: per comparator and level, whether the theory beats it; None if the population is empty."""
    grid = _W["grid"]
    low, high = float(grid[grid > 0].min()), float(grid.max())
    mask = np.all([(placed[k] > low) & (placed[k] < high) for k in ("theory", *RULE4)], axis=0)
    if not mask.any():
        return None
    lines, sigmas, n = values.shape
    means = (values[mask].reshape(-1, n) @ counts.T / n).reshape(int(mask.sum()), sigmas, -1).transpose(0, 2, 1)
    measured = placements(grid, means, BEYOND)
    e_theory = errors(measured, placed["theory"][mask])
    out = {}
    for name in names:
        d = np.median(e_theory - errors(measured, placed[name][mask]), axis=0)
        bounds = _percentiles(d, list(LEVELS.values()))
        out[name] = {level: bool(b < 0) for level, b in zip(LEVELS, bounds)}
    return out


def fixed_placed(lines: list[tuple]) -> dict[str, np.ndarray]:
    return {v: np.array([_W["placed"][key][v] for key in lines]) for v in VARIANTS}


# ---------------------------------------------------------------- one (prefix, world, model, anchoring)


def decide(k: int, total: int, bar: float, at_least: bool) -> tuple[bool, bool]:
    """(resolved, meets) for a share k / total against a bar, by the exact 95% interval; unresolved shares are read at their point."""
    lo, hi = clopper_pearson(k, total)
    if at_least:
        return (lo >= bar or hi < bar, (lo >= bar) if (lo >= bar or hi < bar) else k / total >= bar)
    return (hi <= bar or lo > bar, (hi <= bar) if (hi <= bar or lo > bar) else k / total <= bar)


def run_combo(lines: list[tuple], world: str, model: str, anchoring: str, n: int, key: tuple, tracked: list[tuple],
              truth: np.ndarray | None = None, max_datasets: int = MAX_DATASETS) -> dict:  # fmt: skip
    """Batches of data sets of one world; `tracked` lists (rule, bar, at_least) shares, and the batches stop once each is
    resolved against its bar. With nothing tracked, exactly max_datasets data sets are run."""
    rng = np.random.default_rng(key)
    pair_index = np.array([_W["pairs"].index(p) for _, p in lines])
    truth = true_curves(world, lines, anchoring) if truth is None else truth
    counts = _counts(n, RESAMPLES)
    gap0 = np.array([_W["gap0"][key_] for key_ in lines])
    gap_sd = np.array([_W["anchors"]["measured"][p]["gap_sd"] for _, p in lines]) * gap_noise_scale(model) / math.sqrt(BASE_EPISODES)
    fixed = fixed_placed(lines)
    tally = {"datasets": 0, "empty": 0, "R4": {lv: 0 for lv in LEVELS}, "R5": {lv: 0 for lv in LEVELS}, "beaten": {c: 0 for c in RULE5}}
    status = {}
    while tally["datasets"] < max_datasets:
        for _ in range(BATCH):
            values = truth[..., None] + draw_noise(rng, model, pair_index, n)
            gaps_new = gap0 + rng.standard_normal(len(lines)) * gap_sd
            anchor = _W["anchors"]["measured"] if anchoring == "measured" else simulated_anchor(rng, model)
            placed = {**fixed, "N1": null_placed("N1", lines, anchor, gaps_new), "N2": null_placed("N2", lines, anchor, gaps_new)}
            result = beaten(values, counts, placed, RULE5)
            tally["datasets"] += 1
            if result is None:
                tally["empty"] += 1
                continue
            for lv in LEVELS:
                tally["R4"][lv] += all(result[c][lv] for c in RULE4)
                tally["R5"][lv] += all(result[c][lv] for c in RULE5)
            for c in RULE5:
                tally["beaten"][c] += result[c]["0.025"]
        status = {f"{rule} {'>=' if at_least else '<='} {bar}": decide(tally[rule]["0.025"], tally["datasets"], bar, at_least) for rule, bar, at_least in tracked}
        if tracked and all(resolved for resolved, _ in status.values()):
            break
    total = tally["datasets"]
    return {"world": world, "model": model, "anchoring": anchoring, "datasets": total, "empty_population": tally["empty"],
            "share": {rule: {lv: tally[rule][lv] / total for lv in LEVELS} for rule in ("R4", "R5")},
            "beaten_share": {c: tally["beaten"][c] / total for c in RULE5},
            "bars": {name: {"resolved": r, "meets": m} for name, (r, m) in status.items()}, "meets": all(m for _, m in status.values())}  # fmt: skip


# ---------------------------------------------------------------- one prefix


def _lines(prefix: list[tuple]) -> list[tuple]:
    return [(s, p) for s in prefix for p in _W["pairs"]]


def gate_prefix(job: tuple) -> dict:
    """The R4 gate (rule="R4") or the no-fold rule (rule="R5") on one prefix; stops at the first failed bar."""
    index, prefix, n, rule = job
    lines = _lines(prefix)
    combos = []
    if rule == "R4":
        plan = [("theory", [("R4", POWER, True)])] + [(w, [("R4", 1.0 - SEVERITY, False)]) for w in SEVERITY_WORLDS]
    else:
        plan = [("theory", [("R5", POWER, True)]), ("no_fold", [("R5", 1.0 - SEVERITY, False)])]
    for world, tracked in plan:
        for model in MODELS:
            for anchoring in ANCHORINGS:
                key = (SEED, DATA_STREAM, index, n, MODELS.index(model))
                result = run_combo(lines, world, model, anchoring, n, key, tracked)
                combos.append(result)
                if not result["meets"]:
                    return {"prefix": index, "settings": prefix, "passes": False, "failed": f"{world} / {model} / {anchoring}", "combos": combos}
    return {"prefix": index, "settings": prefix, "passes": True, "failed": None, "combos": combos}


def permutations(count: int) -> list[list[int]]:
    rng = np.random.default_rng(PLANNING_SEED)
    return [rng.permutation(14).tolist() for _ in range(count)]


def run_rung(pool_args: tuple, settings: list[tuple], perms: list[list[int]], n: int, k: int, rule: str) -> dict:
    """Gate every distinct prefix in permutation-list order; stop once SHARE can no longer be reached. Each rung has its own
    pool, terminated on leaving, so no abandoned prefix keeps a worker busy."""
    seen, jobs = {}, []
    for i, perm in enumerate(perms):
        prefix = tuple(sorted(perm[:k]))
        if prefix not in seen:
            seen[prefix] = i
            jobs.append((i, [settings[j] for j in perm[:k]], n, rule))
    limit = math.floor((1.0 - SHARE) * len(jobs))
    results, failed = [], 0
    with Pool(*pool_args) as pool:
        for result in pool.imap(gate_prefix, jobs):
            results.append(result)
            failed += not result["passes"]
            if failed > limit:
                break
    passed = sum(r["passes"] for r in results)
    reasons: dict[str, int] = {}
    for r in results:
        if r["failed"]:
            reasons[r["failed"]] = reasons.get(r["failed"], 0) + 1
    theory = [c for r in results for c in r["combos"] if c["world"] == "theory"]
    binding = {f"{m} / {a}": {c: float(np.mean([x["beaten_share"][c] for x in theory if x["model"] == m and x["anchoring"] == a])) for c in RULE5}
               for m in MODELS for a in ANCHORINGS if any(x["model"] == m and x["anchoring"] == a for x in theory)}  # fmt: skip
    power_0125 = {f"{m} / {a}": float(np.mean([x["share"][rule]["0.0125"] for x in theory if x["model"] == m and x["anchoring"] == a]))
                  for m in MODELS for a in ANCHORINGS if any(x["model"] == m and x["anchoring"] == a for x in theory)}  # fmt: skip
    complete = len(results) == len(jobs)
    return {"n": n, "k": k, "rule": rule, "distinct_prefixes": len(jobs), "evaluated": len(results), "passed": passed,
            "share_passed": passed / len(jobs) if complete else None, "abandoned": not complete, "passes": complete and passed >= SHARE * len(jobs),
            "failure_reasons": reasons, "theory_world_mean_beaten_share": binding, "theory_world_mean_pass_share_at_0.0125": power_0125,
            "prefixes": [{k_: v for k_, v in r.items() if k_ != "combos"} | {"datasets": sum(c["datasets"] for c in r["combos"])} for r in results],
            "combos": [c | {"prefix": r["prefix"]} for r in results for c in r["combos"]]}  # fmt: skip


# ---------------------------------------------------------------- prediction-space quantities


def prediction_space() -> dict:
    """Per setting and over all 14: the population size and each predictor's median |log ratio| to the theory (predictions only;
    N1 at the true noise-free gap)."""
    grid = _W["grid"]
    low, high = float(grid[grid > 0].min()), float(grid.max())
    out = {}
    for label, settings in [*[(f"{s[0]}, {s[1]}", [s]) for s in _W["settings"]], ("all 14", _W["settings"])]:
        lines = _lines(settings)
        placed = fixed_placed(lines)
        gaps = np.array([_W["gap0"][key] for key in lines])
        for anchoring in ANCHORINGS:
            anchor = _W["anchors"][anchoring]
            placed[f"N1 ({anchoring})"] = null_placed("N1", lines, anchor, gaps)
            placed[f"N2 ({anchoring})"] = null_placed("N2", lines, anchor, gaps)
        entry = {"lines": len(lines)}
        for anchoring in ANCHORINGS:
            names = ("theory", "gain_x0.75", "gain_x1.25", f"N1 ({anchoring})", f"N2 ({anchoring})")
            mask = np.all([(placed[k] > low) & (placed[k] < high) for k in names], axis=0)
            entry[f"population ({anchoring})"] = int(mask.sum())
            entry[f"median |log ratio| to the theory ({anchoring})"] = {
                k: (float(np.median(np.abs(np.log(placed[k][mask] / placed["theory"][mask])))) if mask.any() else None)
                for k in ("gain_x0.75", "gain_x1.25", "no_fold", f"N1 ({anchoring})", f"N2 ({anchoring})")}  # fmt: skip
        out[label] = entry
    return out


# ---------------------------------------------------------------- calibration and operating characteristic


def calibrate_prefix(job: tuple) -> dict:
    index, prefix, n, model = job
    lines = _lines(prefix)
    grid = _W["grid"]
    low, high = float(grid[grid > 0].min()), float(grid.max())
    truth_placed = fixed_placed(lines)["theory"]
    planted = {"T": truth_placed, "P": np.clip(truth_placed * math.exp(PLANTED), low, high), "Q": np.clip(truth_placed * math.exp(-PLANTED), low, high)}
    mask = np.all([(p > low) & (p < high) for p in planted.values()], axis=0)
    rng = np.random.default_rng((SEED, DATA_STREAM + 1, index, n, MODELS.index(model)))
    pair_index = np.array([_W["pairs"].index(p) for _, p in lines])
    truth = true_curves("theory", lines, "measured")[mask]
    counts = _counts(n, CALIBRATION_RESAMPLES)
    tally = {"covers_E_P": 0, "covers_D_one_sided": 0, "rejects_P_vs_Q": 0, "rejects_Q_vs_P": 0, "rejects_T_vs_P": 0}
    bias = []
    for _ in range(CALIBRATION_DATASETS):
        values = truth[..., None] + draw_noise(rng, model, pair_index[mask], n)
        means = (values.reshape(-1, n) @ counts.T / n).reshape(int(mask.sum()), len(grid), -1).transpose(0, 2, 1)
        measured, point = placements(grid, means, BEYOND), placements(grid, values.mean(axis=2), BEYOND)
        e = {k: errors(measured, v[mask]) for k, v in planted.items()}
        lo, hi = _percentiles(np.median(e["P"], axis=0), [2.5, 97.5])
        tally["covers_E_P"] += lo <= PLANTED <= hi
        tally["covers_D_one_sided"] += _percentiles(np.median(e["T"] - e["P"], axis=0), [97.5])[0] >= -PLANTED
        tally["rejects_P_vs_Q"] += _percentiles(np.median(e["P"] - e["Q"], axis=0), [97.5])[0] < 0
        tally["rejects_Q_vs_P"] += _percentiles(np.median(e["Q"] - e["P"], axis=0), [97.5])[0] < 0
        tally["rejects_T_vs_P"] += _percentiles(np.median(e["T"] - e["P"], axis=0), [97.5])[0] < 0
        bias.append(float(np.median(errors(point, planted["P"][mask]))) - PLANTED)
    return {"prefix": index, "model": model, "population": int(mask.sum()), "tally": tally, "bias": bias}


def oc_prefix(job: tuple) -> dict:
    index, prefix, n, label, value = job
    lines = _lines(prefix)
    if label == "gain":
        truth = true_curves(f"gain_s{value}", lines, "measured")
    else:
        shifts = np.random.default_rng((SEED, DATA_STREAM + 2, index, int(round(value * 1000)))).standard_normal(len(lines)) * value
        truth = shifted_world(lines, shifts)
    result = run_combo(lines, f"{label} {value}", "gauss", "measured", n, (SEED, DATA_STREAM + 3, index, n), [], truth=truth, max_datasets=OC_DATASETS)
    return {"prefix": index, "label": label, "value": value, "R4_share": result["share"]["R4"]["0.025"], "datasets": result["datasets"]}


# ---------------------------------------------------------------- driver


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(out_dir: Path, kind: str, payload: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{kind}_{stamp}.json"
    with path.open("x", encoding="utf-8") as handle:  # a new file every run; nothing under runs/ is rewritten
        json.dump({"written": stamp, **payload}, handle, indent=1)
        handle.write("\n")
    return path


def _inputs(args) -> dict:
    return {"table": str(args.table), "table_sha256": _sha256(args.table), "settings": str(args.settings), "settings_sha256": _sha256(args.settings),
            "base_map": str(args.base_map), "base_map_sha256": _sha256(args.base_map), "code_sha256": _sha256(Path(__file__))}  # fmt: skip


def cmd_plan(args, pool_args: tuple) -> int:
    settings = _W["settings"]
    perms = permutations(PREFIXES)
    space = prediction_space()
    rungs, design = [], None
    for n, k in (*LADDER, *BEYOND_LADDER):
        rung = run_rung(pool_args, settings, perms, n, k, "R4")
        rungs.append(rung)
        print(f"rung (n {n}, k {k}): {rung['passed']} of {rung['evaluated']} evaluated prefixes pass (of {rung['distinct_prefixes']} distinct)"
              f"{'; abandoned' if rung['abandoned'] else ''}; {'DESIGN' if rung['passes'] else 'no'}; failures {rung['failure_reasons']}", flush=True)  # fmt: skip
        if rung["passes"]:
            design = (n, k)
            break
    no_fold = run_rung(pool_args, settings, perms, *design, "R5") if design else None
    if no_fold:
        print(f"no-fold rule at the design: {no_fold['passed']} of {no_fold['evaluated']} prefixes pass R5 power and no-fold severity"
              f"{'; abandoned' if no_fold['abandoned'] else ''}; no-fold {'ENTERS' if no_fold['passes'] else 'stays reported'}", flush=True)  # fmt: skip
    payload = {"inputs": _inputs(args),
               "parameters": {"ladder": LADDER, "beyond_ladder": BEYOND_LADDER, "prefixes": PREFIXES, "planning_seed": PLANNING_SEED, "share": SHARE,
                              "power_bar": POWER, "severity_bar": SEVERITY, "batch": BATCH, "max_datasets": MAX_DATASETS, "resamples": RESAMPLES,
                              "boot_seed": BOOT_SEED, "seed": SEED, "data_stream": DATA_STREAM, "base_episodes": BASE_EPISODES, "models": MODELS,
                              "corner": {"spread": CORNER_SPREAD, "rho": CORNER_RHO}, "anchorings": ANCHORINGS, "rule4": RULE4, "rule5": RULE5,
                              "severity_worlds": SEVERITY_WORLDS, "levels": LEVELS, "grid": _W["grid"].tolist(), "rho": _W["rho"]},
               "blindness": "no file under runs/claim_a/ and no runs/phase/phase_20261126_* file was read; true curves are stage-3 predictions; noise is from the dev base map",
               "prediction_space": space, "rungs": rungs, "design": design, "no_fold_rule": no_fold}  # fmt: skip
    path = _write(args.out, "prefix_gate", payload)
    print(f"design {design}; wrote {path}")
    return 0


def _design(args) -> tuple[int, int]:
    """The plan file's design, or the (n, k) given with --design when the plan names none."""
    design = json.loads(args.plan.read_text(encoding="utf-8"))["design"]
    if design and args.design and tuple(args.design) != tuple(design):
        raise ValueError(f"--design {args.design} differs from the plan's design {design}")
    if not (design or args.design):
        raise ValueError("the plan file names no design; give --design N K")
    return tuple(design or args.design)


def cmd_calibrate(args, pool_args: tuple) -> int:
    n, k = _design(args)
    settings, perms = _W["settings"], permutations(PREFIXES)
    jobs = [(i, [settings[j] for j in perms[i][:k]], n, model) for model in MODELS for i in range(CALIBRATION_PREFIXES)]
    with Pool(*pool_args) as pool:
        results = list(pool.imap(calibrate_prefix, jobs))
    nominal = {"covers_E_P": 0.95, "covers_D_one_sided": 0.975, "rejects_P_vs_Q": 0.025, "rejects_Q_vs_P": 0.025, "rejects_T_vs_P": None}
    summary, by_model = [], {}
    for model in MODELS:
        rs = [r for r in results if r["model"] == model]
        total = CALIBRATION_DATASETS * len(rs)
        shares = {}
        for name in nominal:
            count = sum(r["tally"][name] for r in rs)
            shares[name] = {"share": count / total, "count": int(count), "datasets": total, "clopper_pearson_95": clopper_pearson(int(count), total), "nominal": nominal[name]}
        bias = [b for r in rs for b in r["bias"]]
        by_model[model] = {"populations": [r["population"] for r in rs], "shares": shares, "E_P_bias": {"mean": float(np.mean(bias)), "sd": float(np.std(bias, ddof=1))}}
        summary.append(f"{model}: " + "; ".join(f"{name} {s['share']:.4f} ({s['count']} of {s['datasets']}; exact 95% [{s['clopper_pearson_95'][0]:.4f}, "
                                                 f"{s['clopper_pearson_95'][1]:.4f}]; nominal {s['nominal']})" for name, s in shares.items())
                       + f"; E_P bias mean {by_model[model]['E_P_bias']['mean']:.4f}")  # fmt: skip
    print("\n".join(summary))
    payload = {"inputs": {**_inputs(args), "plan": str(args.plan), "plan_sha256": _sha256(args.plan)},
               "parameters": {"design": [n, k], "prefixes": CALIBRATION_PREFIXES, "datasets_per_prefix": CALIBRATION_DATASETS, "resamples": CALIBRATION_RESAMPLES,
                              "planted_log_shift": PLANTED, "models": MODELS, "grid": _W["grid"].tolist()},
               "blindness": "no file under runs/claim_a/ and no runs/phase/phase_20261126_* file was read; theory-true design-time world",
               "results": by_model, "summary": summary}  # fmt: skip
    print(f"wrote {_write(args.out, 'prefix_calibration', payload)}")
    return 0


def cmd_oc(args, pool_args: tuple) -> int:
    n, k = _design(args)
    settings, perms = _W["settings"], permutations(PREFIXES)
    points = [("gain", s) for s in OC_GAINS] + [("tau", t) for t in OC_TAUS]
    jobs = [(i, [settings[j] for j in perms[i][:k]], n, label, value) for label, value in points for i in range(OC_PREFIXES)]
    with Pool(*pool_args) as pool:
        results = list(pool.imap(oc_prefix, jobs))
    curve, summary = [], []
    for label, value in points:
        rs = [r for r in results if r["label"] == label and r["value"] == value]
        mean = float(np.mean([r["R4_share"] for r in rs]))
        curve.append({"label": label, "value": value, "mean_R4_pass_share": mean, "prefixes": len(rs), "datasets": [r["datasets"] for r in rs]})
        summary.append(f"{label} {value}: mean R4 pass share {mean:.4f} over {len(rs)} prefixes")
    print("\n".join(summary))
    payload = {"inputs": {**_inputs(args), "plan": str(args.plan), "plan_sha256": _sha256(args.plan)},
               "parameters": {"design": [n, k], "prefixes": OC_PREFIXES, "model": "gauss", "anchoring": "measured", "gains": OC_GAINS, "taus": OC_TAUS,
                              "batch": BATCH, "max_datasets": MAX_DATASETS, "resamples": RESAMPLES},
               "blindness": "no file under runs/claim_a/ and no runs/phase/phase_20261126_* file was read; descriptive design-time worlds",
               "curve": curve, "summary": summary}  # fmt: skip
    print(f"wrote {_write(args.out, 'prefix_oc', payload)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "calibrate", "oc"))
    parser.add_argument("table", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("base_map", type=Path)
    parser.add_argument("--plan", type=Path, help="a plan file whose design (n, k) is used by calibrate and oc")
    parser.add_argument("--design", type=int, nargs=2, metavar=("N", "K"), help="(n, k) for calibrate and oc when the plan names no design")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    init = (str(args.table), str(args.settings), str(args.base_map))
    try:
        _init(*init)
        return {"plan": cmd_plan, "calibrate": cmd_calibrate, "oc": cmd_oc}[args.command](args, (args.workers, _init, init))
    except (KeyError, ValueError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    sys.exit(main())
