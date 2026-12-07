"""A-acc's census gate: the planning table that fixes the episode count n, and the deciding gate that runs at freeze
(decisions/2026-12-07-claim-a.md, the 2026-12-07 review's items I2, I3, W1, W2, W4 and W6).

    python experiments/claim_a_acc_census_gate.py plan predictions/claim-a-acc-2026-12-07/stage3e5_table.json \\
        predictions/claim-a-acc-2026-12-07/grid_0.8/settings.json runs/phase/<dev base map>.json --out runs/claim_a_acc_design
    python experiments/claim_a_acc_census_gate.py decide <the same table and settings> runs/phase/<E5 dev base map A>.json \\
        --rerun runs/phase/<its rerun B>.json --spent <D1> <D2> <D3> --column <C at each setting> ... \\
        --comparator N1=n1.json --comparator N2=n2.json [--comparator N3=n3.json] --plan <census_plan file> --out runs/claim_a_acc_design

The test is the census of the settings file's settings (the 14 unspent lattice settings), every line of every setting.
The rule simulated is claim_a_acc_score.py's with population "comparators": a line is scored when at least one rule
comparator places its crossing strictly inside the grid, whatever the theory places, and every predictor's censored
placement scores. The theory passes when, for every rule comparator c, the upper percentile of D_c's bootstrap
distribution lies below 0. Two levels are tracked: the 97.5th percentile (one-sided 0.025) and the 98.75th (0.0125).

Worlds. "theory": every line's true contrast curve is the stage-3 closure's. "mid:c", one per rule comparator: every
line's true crossing lies at the geometric midpoint of the theory's and c's noise-free placements, where D_c's true
value is 0, so the share of data sets in which the theory beats c there is the size of that comparison at the rule's
own geometry. Two more null constructions per comparator, used by `decide`: "shift:c", the same midpoint reached by a
log-sigma move of the closure's curve on every line where it has a crossing (no gain family), and "split:c", alternate
lines with their truth at the theory's placement and the others at c's, a composite null with D_c's median near 0.
The midpoint curve is the closure's own gain family, C_s = -G0 + s (C + G0), with s chosen so that its
placed crossing is the midpoint; when no s reaches it the theory's curve is moved in log sigma, and when the theory has
no crossing on the grid the truth is the small-noise quadratic -a (1 - (sigma / m)^2) crossing at the midpoint m, with
a = max(|G0|, 0.001) (each route counted per world in `routes`).

Noise. "gauss": Gaussian at the base map's per-line SDs (cut to the grid, interpolated linearly in log sigma), with a
common per-episode component of correlation rho_c (the map's mean off-diagonal residual correlation, floored at 0) and a
component shared by the same (delay, lam) line at every setting, so that the same line at two settings correlates
rho_x >= rho_c. "corner": the same with the SDs x 1.5 (at decide, per line the larger of 1.5 and the sigma = 0 columns'
SD ratio f) and rho_c x 2. "empirical": whole episodes of the base map's residual vectors resampled, the same episodes
for every line, so the same line at every setting draws the same residuals (cross-setting correlation 1);
"empirical_x1.5": the same with every residual x 1.5; "empirical_f" (decide): the same with each line's residuals x
max(1.5, f), cross-setting correlation 1 together with the per-line inflation.

`plan` (base map: a dev map at the base setting; no dev value at a test setting). For n in N_GRID and rho_x in
RHO_X_GRID (rho_c itself, 0.5, 1), PLAN_DATASETS data sets of every world under gauss and corner at that rho_x and
under both empirical models, with N1 and N2 formed per data set from the base map's crossings and gaps, N1's new gap
being the true gap plus the noise of a sigma = 0 column of the map's episode count. (The deciding gate uses the real
prediction files, so the null's anchoring is measured there; the planning gate follows it.) The design rule, per
(n, rho_x): the level is the 97.5th percentile if, in every mid:c world under every model, the exact 95% lower bound of
the share in which the theory beats c is at most 0.025; else the 98.75th if the same holds there; else none. The design
passes if a level exists and, under every model, the exact 95% lower bound of the theory world's rule pass share at
that level is at least 0.80. The design n is the smallest passing n at the smallest grid rho_x at or above the
measured one (decided after the dev maps D measure rho_x); `decide --plan` applies that rule itself. The rules'
stated level is always one-sided NOMINAL = 0.025; the percentile is a calibration device. The plan reads the size at
its point value (its 400 data sets cannot resolve an upper bound near 0.025) and the power at its exact lower bound;
the deciding gate reads the size at its exact upper bound (design_check, readings).

`decide` (the dev cells of decisions/2026-12-07-claim-a.md): checks every dev report against its rule (tier, episodes,
setting, horizon, class sizes, grid, shared episode seeds; D at exactly the three named settings); requires
tools/compare_phase_reports.py A B to PASS; cuts A to the grid; takes rho_c from A, rho_x from A and the spent maps D (the mean over the grid's positive sigmas, the lines
and the map pairs of the same line's per-episode correlation across the shared episodes, floored at rho_c), f from the
sigma = 0 columns C; takes the rule comparators' predictions from their files (fixed, as in the test); runs
DECIDE_DATASETS data sets of the theory world and DECIDE_NULL_DATASETS of every null world (mid, shift, split for every
rule comparator) under DECIDE_MODELS, with DECIDE_RESAMPLES inner resamples; reads the size at its exact upper bound;
takes n from the plan's design rule only; reports the closure's G0 against the columns' measured gaps; prints PASS or
FAIL with every share, and writes a new file naming the plan's hash. The "lost" status of a comparator is licensed only
if, at the chosen percentile, the null worlds' shares in which c is shown closer pass the same upper-bound reading.

`oc` (descriptive, not a bar): at the plan's design for a stated rho_x label, OC_DATASETS data sets of worlds "gain:s"
(the closure with its noise gain x s, s in OC_GAINS) under the corner model at that rho_x and empirical_x1.5, reporting
each pass share with its exact interval and, on each side of 1, the smallest gain error whose pass share has an exact
upper bound of at most 0.20 under both models: what a pass bounds. `decide` runs the same worlds on the real files.

Reads no file under runs/claim_a/ and refuses any map whose name starts with phase_20261126_. Prints shares, counts,
intervals and hashes, never a crossing.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from claim_a_acc_power import BEYOND, CONTRAST, clopper_pearson, residual_correlation, shifted_curve, variant_curve
from claim_a_acc_prefix_gate import log_sigma_interp, null_prediction
from claim_a_acc_score import _predictions_only, errors
from claim_a_power import placed_prediction, placements, resample_counts
from score_phase_predictions import _percentiles, crossing, measured_lines

ROOT = Path(__file__).resolve().parents[1]
RULE4 = ("gain_x0.75", "gain_x1.25", "N1", "N2")
VARIANTS = ("theory", "gain_x0.75", "gain_x1.25")
LEVELS = {"0.025": 97.5, "0.0125": 98.75}
NOMINAL = 0.025
POWER = 0.80
N_GRID = (400, 600, 800, 1000)
RHO_X_GRID = ("rho_c", 0.5, 1.0)
PLAN_DATASETS = 400
PLAN_RESAMPLES = 1000
DECIDE_DATASETS = 1000
DECIDE_NULL_DATASETS = 2000
DECIDE_RESAMPLES = 2000
DECIDE_MODELS = ("gauss", "corner", "empirical", "empirical_x1.5", "empirical_f")
NULL_KINDS = ("mid", "shift", "split")
COMPARATOR_FILES = ("N1", "N2", "N3")
D_SETTINGS = ((0.4, 0.025), (0.2, 0.1), (0.1, 0.025))
GRID14 = (0.0, 0.025, 0.035, 0.05, 0.071, 0.1, 0.141, 0.2, 0.283, 0.4, 0.566, 0.8, 1.131, 1.6)
DECIDE_EPISODES = 100
OC_GAINS = (0.85, 0.9, 0.95, 1.05, 1.1, 1.15)
OC_DATASETS = 200
OC_MODELS = ("corner", "empirical_x1.5")
BOOT_SEED = 0
SEED = 0
DATA_STREAM = 7
BASE_SETTING = (0.1, 0.05)
CORNER_SPREAD, CORNER_RHO = 1.5, 2.0
S_GRID = np.exp(np.linspace(math.log(0.02), math.log(50.0), 600))
SETTING_KEYS = ("kappa", "delta", "horizon")

_S: dict = {}  # the prepared state, set once per process
CODE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # read at import, so an output names the code that ran


# ---------------------------------------------------------------- inputs


def check_map(report: dict, name: str, setting: tuple | None = None, episodes: int | None = None, sigmas: list | None = None) -> None:
    if name.startswith("phase_20261126_"):
        raise ValueError("no value of runs/phase/phase_20261126_* is read by a session that decides anything about Claim A")
    if report["args"].get("tier") != "dev":
        raise ValueError(f"{name} is not a dev-tier report")
    inst = report["instance"]
    if setting is not None and (inst["kappa"], inst["delta"]) != setting:
        raise ValueError(f"{name} is at {(inst['kappa'], inst['delta'])}, not {setting}")
    if episodes is not None and len(report["evaluation_episode_seeds"]) != episodes:
        raise ValueError(f"{name} has {len(report['evaluation_episode_seeds'])} episodes, not {episodes}")
    if sigmas is not None and sorted({r["sigma"] for r in report["results"]}) != sorted(sigmas):
        raise ValueError(f"{name} is not on the grid {sorted(sigmas)}")


def cut_lines(report: dict, max_sigma: float) -> dict[tuple[int, float], tuple[np.ndarray, np.ndarray]]:
    """(delay, lam) -> (sigmas <= max_sigma, per-episode contrast (sigmas, episodes))."""
    lines, _ = measured_lines([report], CONTRAST)
    out = {}
    for (_, _, _, delay, lam), (sigmas, values) in lines.items():
        keep = sigmas <= max_sigma
        out[(delay, lam)] = (sigmas[keep], values[keep])
    return out


def anchor_of(lines: dict) -> dict:
    """(delay, lam) -> the base line's crossing, sign, noise-free gap and the gap's per-episode SD."""
    out = {}
    for pair, (sigmas, values) in lines.items():
        means = values.mean(axis=1)
        sigma_star, sign = crossing(sigmas, means, BEYOND)
        zero = int(np.flatnonzero(sigmas == 0.0)[0])
        out[pair] = {"sigma_star": sigma_star, "sign": sign, "gap": -BEYOND * float(means[zero]), "gap_sd": float(values[zero].std(ddof=1))}
    return out


def prepare(table: list[dict], cfg: dict, base_map: dict) -> dict:
    grid = np.asarray(cfg["sigmas"], dtype=float)
    settings = [tuple(s[k] for k in SETTING_KEYS) for s in cfg["settings"]]
    pairs = [(d, lam) for d in cfg["delays"] for lam in cfg["lams"]]
    rows = {(r["kappa"], r["delta"], r["horizon"], r["delay"], r["lam"]): r for r in table}
    lines = cut_lines(base_map, float(grid.max()))
    if sorted(lines) != sorted(pairs):
        raise ValueError("the base map's (delay, lam) lines are not the settings file's")
    map_sigmas = lines[pairs[0]][0]
    sd = np.stack([log_sigma_interp(grid, map_sigmas, lines[p][1].std(axis=1, ddof=1)) for p in pairs])
    residuals = np.stack([log_sigma_interp(grid, map_sigmas, (lines[p][1] - lines[p][1].mean(axis=1, keepdims=True)).T) for p in pairs])
    keys = [(s, p) for s in settings for p in pairs]
    curves = {k: {v: np.asarray(rows[(*k[0], *k[1])]["C"][v][: len(grid)], dtype=float) for v in VARIANTS} for k in keys}
    return {"grid": grid, "settings": settings, "pairs": pairs, "keys": keys, "sd": sd, "residuals": residuals,
            "rho_c": max(0.0, residual_correlation({(0, 0, 0, *p): lines[p] for p in pairs})), "anchor": anchor_of(lines), "curves": curves,
            "gap0": np.array([rows[(*k[0], *k[1])]["G0"] for k in keys]),
            "placed": {v: np.array([placed_prediction(grid, crossing(grid, curves[k][v], BEYOND), BEYOND) for k in keys]) for v in VARIANTS},
            "pair_index": np.array([pairs.index(p) for _, p in keys]), "base_episodes": int(lines[pairs[0]][1].shape[1]), "spread": None}  # fmt: skip


def _init(state: dict) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    _S.clear()
    _S.update(state)
    _S["counts"] = {}


def _counts(n: int, resamples: int) -> np.ndarray:
    if (n, resamples) not in _S["counts"]:
        _S["counts"][(n, resamples)] = resample_counts(n, resamples, BOOT_SEED)
    return _S["counts"][(n, resamples)]


# ---------------------------------------------------------------- noise


def model_parameters(model: str, rho_x: float) -> tuple[str, float, float, float]:
    """(kind, spread, rho_c, rho_x) of a named model; rho_x is floored at that model's rho_c and capped at 1."""
    rho_c = _S["rho_c"]
    if model == "gauss":
        return ("gauss", 1.0, rho_c, min(1.0, max(rho_x, rho_c)))
    if model == "corner":
        rc = min(1.0, CORNER_RHO * rho_c)
        return ("gauss", CORNER_SPREAD, rc, min(1.0, max(rho_x, rc)))
    if model == "empirical":
        return ("empirical", 1.0, rho_c, 1.0)
    if model in ("empirical_x1.5", "empirical_f"):
        return ("empirical", CORNER_SPREAD, rho_c, 1.0)
    raise ValueError(f"unknown model {model!r}")


def line_spread(model: str) -> np.ndarray:
    """Per-line SD multiplier: 1, or 1.5, or at decide (corner and empirical_f) the larger of 1.5 and the columns' ratio f."""
    lines = len(_S["keys"])
    if model in ("corner", "empirical_f") and _S["spread"] is not None:
        return np.maximum(CORNER_SPREAD, _S["spread"])
    return np.full(lines, model_parameters(model, 0.0)[1])


def draw_noise(rng: np.random.Generator, model: str, rho_x: float, pair_index: np.ndarray, spread: np.ndarray, n: int) -> np.ndarray:
    """(lines, sigmas, n) noise; lines with the same pair share the cross-setting component (Gaussian) or the residuals (empirical)."""
    kind, _, rho_c, rx = model_parameters(model, rho_x)
    if kind == "empirical":
        res = _S["residuals"][pair_index]
        idx = rng.integers(0, res.shape[1], n)
        return spread[:, None, None] * res[:, idx, :].transpose(0, 2, 1)
    sd = spread[:, None] * _S["sd"][pair_index]
    common = rng.standard_normal(n)
    shared = rng.standard_normal((len(_S["pairs"]), sd.shape[1], n))[pair_index]
    own = rng.standard_normal((*sd.shape, n))
    return sd[..., None] * (math.sqrt(rho_c) * common + math.sqrt(rx - rho_c) * shared + math.sqrt(1.0 - rx) * own)


# ---------------------------------------------------------------- comparators and worlds


def null_placements(anchor: dict, gaps: np.ndarray) -> dict[str, np.ndarray]:
    grid = _S["grid"]
    out = {}
    for name in ("N1", "N2"):
        out[name] = np.array([placed_prediction(grid, null_prediction(name, anchor[p], s, g), BEYOND) for (s, p), g in zip(_S["keys"], gaps)])
    return out


def midpoint_curve(curve: np.ndarray, gap0: float, target: float, family: bool = True) -> tuple[np.ndarray, str]:
    """The truth whose placed crossing is `target`: a member of the closure's gain family, else a log-sigma move of the
    closure's curve, else the small-noise quadratic crossing at the target; with the route taken."""
    grid = _S["grid"]
    if family:
        placed = np.array([placed_prediction(grid, crossing(grid, variant_curve(curve, gap0, s), BEYOND), BEYOND) for s in S_GRID])
        gaps = placed - target
        hit = np.flatnonzero(np.sign(gaps[:-1]) != np.sign(gaps[1:]))
    if family and len(hit):
        lo, hi = S_GRID[hit[0]], S_GRID[hit[0] + 1]
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            value = placed_prediction(grid, crossing(grid, variant_curve(curve, gap0, mid), BEYOND), BEYOND) - target
            if np.sign(value) == np.sign(gaps[hit[0]]):
                lo = mid
            else:
                hi = mid
        return variant_curve(curve, gap0, math.sqrt(lo * hi)), "family"
    at, _ = crossing(grid, curve, BEYOND)
    if at is not None:
        factor = target / placed_prediction(grid, (at, BEYOND), BEYOND)
        for _ in range(30):  # the move is linear in log sigma, the placement linear in sigma: correct the factor until they agree
            moved = shifted_curve(grid, curve, factor)
            placed = placed_prediction(grid, crossing(grid, moved, BEYOND), BEYOND)
            if abs(math.log(placed / target)) < 1e-6:
                break
            factor *= target / placed
        return moved, "shift"
    scale, m = max(abs(gap0), 1e-3), target
    for _ in range(30):  # the quadratic crosses at m, the placement interpolates linearly in sigma: correct m until they agree
        quadratic = BEYOND * scale * ((grid / m) ** 2 - 1.0)
        placed = placed_prediction(grid, crossing(grid, quadratic, BEYOND), BEYOND)
        if abs(math.log(placed / target)) < 1e-9:
            break
        m *= target / placed
    return quadratic, "quadratic"


def world_truth(world: str, comparator_placed: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, int]]:
    """(lines, sigmas) true curves of a world and, for a midpoint world, how each line's curve was built."""
    keys, theory = _S["keys"], _S["placed"]["theory"]
    if world == "theory":
        return np.stack([_S["curves"][k]["theory"] for k in keys]), {}
    if world.startswith("gain:"):
        scale = float(world.split(":", 1)[1])
        return np.stack([variant_curve(_S["curves"][k]["theory"], float(g), scale) for k, g in zip(keys, _S["gap0"])]), {}
    kind, name = world.split(":", 1)
    other = comparator_placed[name]
    out, routes = [], {"family": 0, "shift": 0, "quadratic": 0, "theory": 0}
    for i, k in enumerate(keys):
        curve = _S["curves"][k]["theory"]
        if kind == "split" and i % 2 == 0:  # alternate lines: truth at the theory's placement
            out.append(curve)
            routes["theory"] += 1
            continue
        target = other[i] if kind == "split" else math.sqrt(theory[i] * other[i])
        built, route = midpoint_curve(curve, float(_S["gap0"][i]), target, family=(kind != "shift"))
        out.append(built)
        routes[route] += 1
    return np.stack(out), routes


# ---------------------------------------------------------------- one data set and one combination


def evaluate(values: np.ndarray, counts: np.ndarray, placed: dict[str, np.ndarray], rule: tuple[str, ...]) -> dict | None:
    """Per comparator and level, beaten (upper percentile below 0) and lost (lower percentile at or above 0); None if no line is scored."""
    grid = _S["grid"]
    low, high = float(grid[grid > 0].min()), float(grid.max())
    mask = np.any([(placed[c] > low) & (placed[c] < high) for c in rule], axis=0)
    if not mask.any():
        return None
    n = values.shape[2]
    means = (values[mask].reshape(-1, n) @ counts.T / n).reshape(int(mask.sum()), len(grid), -1).transpose(0, 2, 1)
    measured = placements(grid, means, BEYOND)
    e_theory = errors(measured, placed["theory"][mask])
    out = {}
    for c in rule:
        d = np.median(e_theory - errors(measured, placed[c][mask]), axis=0)
        upper = _percentiles(d, list(LEVELS.values()))
        lower = _percentiles(d, [100.0 - q for q in LEVELS.values()])
        out[c] = {lv: (bool(u < 0), bool(lo >= 0)) for lv, u, lo in zip(LEVELS, upper, lower)}
    return out


def run_combo(job: tuple) -> dict:
    """One (world, model, rho_x) at one n: fixed data sets, tallies of rule passes and of each comparator beaten and lost."""
    world, model, rho_x, n, datasets, resamples, key, fixed = job
    rng = np.random.default_rng(key)
    counts = _counts(n, resamples)
    rule = tuple(fixed) if fixed else RULE4
    spread = line_spread(model)
    gap_sd = np.array([_S["anchor"][p]["gap_sd"] for _, p in _S["keys"]]) * spread / math.sqrt(_S["base_episodes"])
    if fixed:
        noise_free = {**{v: _S["placed"][v] for v in VARIANTS[1:]}, **{c: np.asarray(fixed[c]) for c in fixed if c not in VARIANTS}}
    else:
        noise_free = {**{v: _S["placed"][v] for v in VARIANTS[1:]}, **null_placements(_S["anchor"], _S["gap0"])}
    truth, routes = world_truth(world, noise_free)
    tally = {"datasets": 0, "empty": 0, "pass": {lv: 0 for lv in LEVELS}, "beaten": {c: {lv: 0 for lv in LEVELS} for c in rule},
             "lost": {c: {lv: 0 for lv in LEVELS} for c in rule}}  # fmt: skip
    for _ in range(datasets):
        values = truth[..., None] + draw_noise(rng, model, rho_x, _S["pair_index"], spread, n)
        if fixed:
            placed = {"theory": _S["placed"]["theory"], **noise_free}
        else:
            gaps = _S["gap0"] + rng.standard_normal(len(_S["keys"])) * gap_sd
            placed = {"theory": _S["placed"]["theory"], **{v: _S["placed"][v] for v in VARIANTS[1:]}, **null_placements(_S["anchor"], gaps)}
        result = evaluate(values, counts, placed, rule)
        tally["datasets"] += 1
        if result is None:
            tally["empty"] += 1
            continue
        for lv in LEVELS:
            tally["pass"][lv] += all(result[c][lv][0] for c in rule)
            for c in rule:
                tally["beaten"][c][lv] += result[c][lv][0]
                tally["lost"][c][lv] += result[c][lv][1]
    return {"world": world, "model": model, "rho_x": rho_x, "n": n, "routes": routes, **tally}


# ---------------------------------------------------------------- the rules


def interval(k: int, total: int) -> list[float]:
    return clopper_pearson(int(k), int(total))


READINGS = ("upper", "point", "lower")


def design_check(combos: list[dict], rule: tuple[str, ...], reading: str = "upper") -> dict:
    """The level rule and the power rule over a set of combinations (every model of one design).

    The stated level is one-sided NOMINAL; the percentile is the first of LEVELS at which every null world's share of
    "the theory beats c" is at most NOMINAL by `reading`: "upper", its exact 95% upper bound (the deciding gate);
    "point", its point value (the planning table, whose data sets cannot resolve an upper bound near NOMINAL); "lower",
    its exact lower bound (the first planning code's lenient reading, reported only). Power: the theory world's rule pass
    share has an exact 95% lower bound of at least POWER at that percentile under every model. "lost" is licensed when
    the null worlds' lost shares pass the same reading.
    """
    if reading not in READINGS:
        raise ValueError(f"unknown reading {reading!r}")
    pick = {"upper": lambda k, n, iv: iv[1], "point": lambda k, n, iv: k / n, "lower": lambda k, n, iv: iv[0]}[reading]
    sizes = {lv: {} for lv in LEVELS}
    for c in combos:
        kind = c["world"].split(":", 1)[0]
        if kind not in NULL_KINDS:
            continue
        name = c["world"].split(":", 1)[1]
        for lv in LEVELS:
            iv, lost_iv = interval(c["beaten"][name][lv], c["datasets"]), interval(c["lost"][name][lv], c["datasets"])
            sizes[lv][f"{c['world']} / {c['model']}"] = {"size": c["beaten"][name][lv] / c["datasets"], "exact_95": iv, "read": pick(c["beaten"][name][lv], c["datasets"], iv),
                                                         "lost_share": c["lost"][name][lv] / c["datasets"], "lost_exact_95": lost_iv,
                                                         "lost_read": pick(c["lost"][name][lv], c["datasets"], lost_iv)}  # fmt: skip
    level = next((lv for lv in LEVELS if sizes[lv] and all(v["read"] <= NOMINAL for v in sizes[lv].values())), None)
    power = {}
    for c in combos:
        if c["world"] == "theory":
            power[c["model"]] = {lv: {"share": c["pass"][lv] / c["datasets"], "exact_95": interval(c["pass"][lv], c["datasets"])} for lv in LEVELS}
    passes = level is not None and all(v[level]["exact_95"][0] >= POWER for v in power.values())
    lost_licensed = level is not None and all(v["lost_read"] <= NOMINAL for v in sizes[level].values())
    return {"reading": reading, "level": level, "passes": bool(passes), "lost_licensed": bool(lost_licensed), "power": power, "sizes": sizes}


def plan_rows(plan: dict, reading: str = "point") -> list[dict]:
    """The design table of a census_plan file recomputed from its combinations under a reading."""
    rows = []
    for n in sorted({c["n"] for c in plan["combos"]}):
        for label in RHO_X_GRID:
            chosen = [c for c in plan["combos"] if c["n"] == n and (c["model"].startswith("empirical") or c["rho_x_label"] == label)]
            rows.append({"n": n, "rho_x": label, **design_check(chosen, RULE4, reading)})
    return rows


# ---------------------------------------------------------------- commands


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


def _rho_value(rho_x, rho_c: float) -> float:
    return rho_c if rho_x == "rho_c" else float(rho_x)


def cmd_plan(args, state: dict) -> int:
    rho_c = state["rho_c"]
    jobs = []
    for n in N_GRID:
        for mi, (model, rho_x) in enumerate([(m, r) for m in ("gauss", "corner") for r in RHO_X_GRID] + [("empirical", 1.0), ("empirical_x1.5", 1.0)]):
            for world in ("theory", *(f"mid:{c}" for c in RULE4)):
                jobs.append((world, model, rho_x, n, PLAN_DATASETS, PLAN_RESAMPLES, (SEED, DATA_STREAM, n, mi), None))
    with Pool(args.workers, initializer=_init, initargs=(state,)) as pool:
        combos = list(pool.imap(run_combo, [(w, m, _rho_value(r, rho_c), n, d, rs, k, f) for w, m, r, n, d, rs, k, f in jobs]))
    for c, job in zip(combos, jobs):
        c["rho_x_label"] = job[2]
    table, summary = [], []
    for n in N_GRID:
        for label in RHO_X_GRID:
            chosen = [c for c in combos if c["n"] == n and (c["model"].startswith("empirical") or c["rho_x_label"] == label)]
            check = design_check(chosen, RULE4, "point")
            table.append({"n": n, "rho_x": label, "rho_x_value": _rho_value(label, rho_c), **check,
                          "lenient_lower_bound_reading": {k: design_check(chosen, RULE4, "lower")[k] for k in ("level", "passes")}})  # fmt: skip
            worst = min(v[check["level"] or "0.0125"]["exact_95"][0] for v in check["power"].values())
            summary.append(f"n {n}, rho_x {label}: level {check['level']}; {'PASS' if check['passes'] else 'FAIL'}; smallest power lower bound "
                           f"{worst:.4f}; lost licensed {check['lost_licensed']}")  # fmt: skip
    print("\n".join(summary))
    payload = {"inputs": _inputs(args), "parameters": _parameters(state, PLAN_DATASETS, PLAN_RESAMPLES) | {"n_grid": N_GRID, "rho_x_grid": RHO_X_GRID},
               "blindness": "no file under runs/claim_a/ and no runs/phase/phase_20261126_* file was read; true curves are stage-3 predictions; noise from a dev map at the base setting",
               "table": table, "combos": combos, "summary": summary}  # fmt: skip
    print(f"wrote {_write(args.out, 'census_plan', payload)}")
    return 0


def oc_summary(combos: list[dict], level: str | None = None) -> dict:
    """Each gain world's pass share with its exact interval, and per side of 1 the smallest gain error whose pass share has
    an exact 95% upper bound of at most 1 - POWER under every OC model at `level` (None if no gain on that side does)."""
    rows = [{"world": c["world"], "model": c["model"], "rho_x": c["rho_x"], "datasets": c["datasets"],
             "pass_share": {lv: c["pass"][lv] / c["datasets"] for lv in LEVELS}, "exact_95": {lv: interval(c["pass"][lv], c["datasets"]) for lv in LEVELS}}
            for c in combos if c["world"].startswith("gain:")]  # fmt: skip
    lv = level or "0.025"
    resolved = {}
    for side, keep in (("below_1", lambda g: g < 1), ("above_1", lambda g: g > 1)):
        gains = sorted({float(r["world"].split(":")[1]) for r in rows if keep(float(r["world"].split(":")[1]))}, key=lambda g: abs(math.log(g)))
        ok = [g for g in gains if all(r["exact_95"][lv][1] <= 1.0 - POWER for r in rows if float(r["world"].split(":")[1]) == g)]
        resolved[side] = ok[0] if ok else None
    return {"level": lv, "curve": rows, "smallest_gain_failed_at_0.80": resolved}


def cmd_oc(args, state: dict) -> int:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    label = args.rho_x_label if args.rho_x_label == "rho_c" else float(args.rho_x_label)
    passing = sorted(row["n"] for row in plan_rows(plan, "point") if row["rho_x"] == label and row["passes"])
    n = args.n or (passing[0] if passing else max(N_GRID))
    rho_x = _rho_value(label, state["rho_c"])
    jobs = [(f"gain:{s}", model, rho_x, n, OC_DATASETS, PLAN_RESAMPLES, (SEED, DATA_STREAM + 2, n, OC_MODELS.index(model)), None)
            for model in OC_MODELS for s in OC_GAINS]  # fmt: skip
    with Pool(args.workers, initializer=_init, initargs=(state,)) as pool:
        combos = list(pool.imap(run_combo, jobs))
    curve = oc_summary(combos)
    summary = [f"n {n}, rho_x {label}: {c['world']} / {c['model']}: pass share 0.025 {c['pass_share']['0.025']:.3f} exact 95% "
               f"[{c['exact_95']['0.025'][0]:.3f}, {c['exact_95']['0.025'][1]:.3f}], 0.0125 {c['pass_share']['0.0125']:.3f}" for c in curve["curve"]]  # fmt: skip
    summary.append(f"smallest gain error failed at 0.80 by the exact upper bound: {curve['smallest_gain_failed_at_0.80']}")
    print("\n".join(summary))
    payload = {"inputs": {**_inputs(args), "plan": str(args.plan), "plan_sha256": _sha256(args.plan)},
               "parameters": _parameters(state, OC_DATASETS, PLAN_RESAMPLES) | {"n": n, "rho_x_label": args.rho_x_label, "rho_x": rho_x, "gains": OC_GAINS, "models": OC_MODELS},
               "blindness": "no file under runs/claim_a/ and no runs/phase/phase_20261126_* file was read; descriptive design-time worlds",
               "curve": curve, "combos": combos, "summary": summary}  # fmt: skip
    print(f"wrote {_write(args.out, 'census_oc', payload)}")
    return 0


def cross_setting_correlation(maps: list[dict], grid: np.ndarray) -> dict:
    """Mean over the grid's positive sigmas, the lines and the map pairs of the same line's per-episode correlation."""
    cut = [cut_lines(m, float(grid.max())) for m in maps]
    per_sigma = []
    for j, s in enumerate(grid):
        if s == 0:
            continue
        values = []
        for a in range(len(cut)):
            for b in range(a + 1, len(cut)):
                for pair in cut[a]:
                    x, y = cut[a][pair][1][j], cut[b][pair][1][j]
                    if x.std() > 0 and y.std() > 0:
                        values.append(float(np.corrcoef(x, y)[0, 1]))
        per_sigma.append(float(np.mean(values)) if values else float("nan"))
    finite = [v for v in per_sigma if np.isfinite(v)]
    return {"per_sigma": per_sigma, "rho_x": float(np.mean(finite)) if finite else float("nan")}


def column_factors(columns: list[dict], base: dict, settings: list[tuple], pairs: list[tuple]) -> tuple[np.ndarray, float]:
    """Per line (setting-major) f = SD of the setting's sigma = 0 column / SD of the base map at sigma 0, and the mean
    same-line correlation across settings at sigma 0."""
    by_setting = {}
    for column in columns:
        inst = column["instance"]
        lines, _ = measured_lines([column], CONTRAST)
        by_setting[(inst["kappa"], inst["delta"], inst["horizon_quarters"])] = {k[3:]: v for k, v in lines.items()}
    if set(by_setting) != set(settings):
        raise ValueError(f"the columns are at {sorted(by_setting)}, the settings are {sorted(settings)}")
    base_lines = cut_lines(base, 0.0)
    factors = []
    for s in settings:
        for p in pairs:
            sigmas, values = by_setting[s][p]
            if list(sigmas) != [0.0]:
                raise ValueError(f"the column at {s} is not a sigma = 0 column")
            sd_base = float(base_lines[p][1][0].std(ddof=1))
            factors.append(float(values[0].std(ddof=1)) / sd_base if sd_base > 0 else 1.0)
    corr = []
    for i, a in enumerate(settings):
        for b in settings[i + 1:]:
            for p in pairs:
                x, y = by_setting[a][p][1][0], by_setting[b][p][1][0]
                if x.std() > 0 and y.std() > 0:
                    corr.append(float(np.corrcoef(x, y)[0, 1]))
    return np.array(factors), float(np.mean(corr)) if corr else float("nan")


def design_n(plan: dict, rho_x: float) -> tuple[int | None, str | None]:
    """The plan's design rule: the smallest passing n at the smallest grid rho_x at or above the measured rho_x."""
    values = {label: (plan["parameters"]["rho_c"] if label == "rho_c" else float(label)) for label in RHO_X_GRID}
    above = [label for label in RHO_X_GRID if values[label] >= rho_x - 1e-12]
    if not above:
        return None, None
    label = min(above, key=lambda lab: values[lab])
    passing = sorted(row["n"] for row in plan_rows(plan, "point") if row["rho_x"] == label and row["passes"])
    return (passing[0] if passing else None), label


def gap_compatibility(state: dict, columns: list[dict]) -> dict:
    """Descriptive: per setting, the median of the closure's G0 over the C column's measured gap, and the lines whose signs differ."""
    gaps = {}
    for column in columns:
        inst = column["instance"]
        lines, _ = measured_lines([column], CONTRAST)
        gaps[(inst["kappa"], inst["delta"], inst["horizon_quarters"])] = {k[3:]: -BEYOND * float(v[1][0].mean()) for k, v in lines.items()}
    out = {}
    for s in state["settings"]:
        g0 = np.array([state["gap0"][i] for i, (setting, _) in enumerate(state["keys"]) if setting == s])
        measured = np.array([gaps[s][p] for p in state["pairs"]])
        usable = (measured != 0) & (g0 != 0)
        out[f"{s[0]}, {s[1]}"] = {"median_G0_over_measured_gap": float(np.median(g0[usable] / measured[usable])) if usable.any() else None,
                                  "lines_with_opposite_sign": int((np.sign(g0) != np.sign(measured)).sum()), "lines": len(g0)}  # fmt: skip
    return out


def cmd_decide(args, base_map: dict, cfg: dict, table: list[dict]) -> int:
    grid = np.asarray(cfg["sigmas"], dtype=float)
    full = sorted({r["sigma"] for r in base_map["results"]})
    check_map(base_map, args.base_map.name, BASE_SETTING, DECIDE_EPISODES, list(GRID14))
    if not set(grid.tolist()) <= set(full):
        raise ValueError("the base map does not measure every sigma of the grid")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    names = [i.partition("=")[0] for i in args.comparator]
    if len(set(names)) != len(names) or not set(names) <= set(COMPARATOR_FILES) or not {"N1", "N2"} <= set(names):
        raise ValueError(f"the comparator files are N1 and N2 and, if formed, N3, each once; got {names}")
    compare = subprocess.run([sys.executable, str(ROOT / "tools" / "compare_phase_reports.py"), str(args.base_map), str(args.rerun)], capture_output=True, text=True)
    if compare.returncode != 0:
        raise ValueError(f"the base map's rerun does not reproduce it: {compare.stdout.strip().splitlines()[-1] if compare.stdout.strip() else compare.returncode}")
    seeds = base_map["evaluation_episode_seeds"]
    spent = [json.loads(p.read_text(encoding="utf-8")) for p in args.spent]
    columns = [json.loads(p.read_text(encoding="utf-8")) for p in args.column]
    test_settings = {(s["kappa"], s["delta"]) for s in cfg["settings"]}
    for path, report in zip(args.spent, spent):
        check_map(report, path.name, None, DECIDE_EPISODES, grid.tolist())
        if (report["instance"]["kappa"], report["instance"]["delta"]) in test_settings:
            raise ValueError(f"{path.name} sits at a test setting; no dev map at a test setting above sigma 0 is read")
    if sorted((r["instance"]["kappa"], r["instance"]["delta"]) for r in spent) != sorted(D_SETTINGS):
        raise ValueError(f"the spent maps must be at exactly {list(D_SETTINGS)}")
    for path, report in [(args.base_map, base_map), *zip(args.spent, spent), *zip(args.column, columns)]:
        if report["instance"]["horizon_quarters"] != 40 or list(report["args"].get("class_sizes") or [2, 2]) != [2, 2]:
            raise ValueError(f"{path.name} is not horizon 40 with class sizes [2, 2]")
    for path, report in [*zip(args.spent, spent), *zip(args.column, columns)]:
        if report["evaluation_episode_seeds"] != seeds:
            raise ValueError(f"{path.name} does not share the base map's episodes")
    state = prepare(table, cfg, base_map)
    settings = state["settings"]
    for path, report in zip(args.column, columns):
        check_map(report, path.name, None, DECIDE_EPISODES, [0.0])
    factors, sigma0_corr = column_factors(columns, base_map, settings, state["pairs"])
    state["spread"] = factors
    rho = cross_setting_correlation([base_map, *spent], grid)
    rho_x = max(rho["rho_x"], state["rho_c"])
    n, label = design_n(plan, rho_x)
    if n is None:
        print(f"NO DESIGN: the plan has no passing n at the grid rho_x at or above the measured {rho_x:.4f} (label {label}); A-acc is not launched")
        return 1
    fixed = {}
    for item in args.comparator:
        name, _, path = item.partition("=")
        _, _, rows = _predictions_only(Path(path))
        fixed[name] = [placed_prediction(grid, rows[(*s, *p)], BEYOND) for s, p in state["keys"]]
    rule = tuple(c for c in (*RULE4, "N3") if c in fixed or c in VARIANTS)
    missing = [c for c in ("N1", "N2") if c not in fixed]
    if missing:
        raise ValueError(f"the rule comparators {missing} need their prediction files")
    fixed_all = {**{v: state["placed"][v].tolist() for v in VARIANTS[1:]}, **fixed}
    jobs = []
    for mi, model in enumerate(DECIDE_MODELS):
        jobs.append(("theory", model, rho_x, n, DECIDE_DATASETS, DECIDE_RESAMPLES, (SEED, DATA_STREAM + 1, n, mi), fixed_all))
        for kind in NULL_KINDS:
            for c in rule:
                jobs.append((f"{kind}:{c}", model, rho_x, n, DECIDE_NULL_DATASETS, DECIDE_RESAMPLES, (SEED, DATA_STREAM + 1, n, mi), fixed_all))
    jobs += [(f"gain:{s}", model, rho_x, n, OC_DATASETS, DECIDE_RESAMPLES, (SEED, DATA_STREAM + 3, n, OC_MODELS.index(model)), fixed_all)
             for model in OC_MODELS for s in OC_GAINS]  # fmt: skip
    with Pool(args.workers, initializer=_init, initargs=(state,)) as pool:
        combos = list(pool.imap(run_combo, jobs))
    check = design_check([c for c in combos if not c["world"].startswith("gain:")], rule, "upper")
    gap_check = gap_compatibility(state, columns)
    lines08 = cut_lines(base_map, 0.8)
    above = cut_lines(base_map, 1.6)
    sign_changes = sum(1 for p in lines08 if np.sign(above[p][1][-1].mean()) != np.sign(above[p][1][len(lines08[p][0]) - 1].mean())
                       or np.sign(above[p][1][-2].mean()) != np.sign(above[p][1][len(lines08[p][0]) - 1].mean()))  # fmt: skip
    verdict = "PASS" if check["passes"] else "FAIL"
    print(f"DECIDING GATE {verdict}: n {n}, rule {list(rule)}, level {check['level']}, lost licensed {check['lost_licensed']}; rho_c {state['rho_c']:.4f}, "
          f"rho_x {rho_x:.4f}, sigma-0 cross-setting correlation {sigma0_corr:.4f}; base lines changing sign above 0.8: {sign_changes}")  # fmt: skip
    payload = {"inputs": {**_inputs(args), "rerun": str(args.rerun), "rerun_sha256": _sha256(args.rerun), "compare": compare.stdout.strip().splitlines()[-1:],
                          "spent": {str(p): _sha256(p) for p in args.spent}, "columns": {str(p): _sha256(p) for p in args.column},
                          "comparators": {i.partition("=")[0]: [i.partition("=")[2], _sha256(Path(i.partition("=")[2]))] for i in args.comparator},
                          "plan": str(args.plan), "plan_sha256": _sha256(args.plan)},
               "parameters": _parameters(state, DECIDE_DATASETS, DECIDE_RESAMPLES) | {"n": n, "n_from_plan_label": label, "rule": rule, "rho_x": rho_x, "rho_x_measured": rho,
                                                                                      "null_datasets": DECIDE_NULL_DATASETS, "models": DECIDE_MODELS, "null_kinds": NULL_KINDS,
                                                                                      "sigma0_cross_setting_correlation": sigma0_corr, "spread_factors": factors.tolist()},
               "blindness": "no file under runs/claim_a/ was read; true curves are stage-3 predictions; noise and nulls from dev maps",
               "verdict": verdict, "check": check, "operating_characteristic": oc_summary(combos, check["level"]), "gap_compatibility": gap_check,
               "base_lines_changing_sign_above_0.8": sign_changes,
               "combos": combos}  # fmt: skip
    print(f"wrote {_write(args.out, 'census_decide', payload)}")
    return 0 if check["passes"] else 1


def _inputs(args) -> dict:
    return {"table": str(args.table), "table_sha256": _sha256(args.table), "settings": str(args.settings), "settings_sha256": _sha256(args.settings),
            "base_map": str(args.base_map), "base_map_sha256": _sha256(args.base_map), "code_sha256": CODE_SHA256}  # fmt: skip


def _parameters(state: dict, datasets: int, resamples: int) -> dict:
    return {"datasets": datasets, "resamples": resamples, "boot_seed": BOOT_SEED, "seed": SEED, "levels": LEVELS, "nominal": NOMINAL, "power_bar": POWER,
            "corner": {"spread": CORNER_SPREAD, "rho": CORNER_RHO}, "grid": state["grid"].tolist(), "rho_c": state["rho_c"],
            "lines": len(state["keys"]), "population": "comparators: a line is scored when any rule comparator places it inside the grid"}  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "decide", "oc"))
    parser.add_argument("table", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("base_map", type=Path)
    parser.add_argument("--rerun", type=Path, help="decide: the base map's run-1 rerun")
    parser.add_argument("--spent", type=Path, nargs="*", default=[], help="decide: dev maps at spent settings on the same episodes")
    parser.add_argument("--column", type=Path, action="append", default=[], help="decide: the sigma = 0 column at each setting")
    parser.add_argument("--comparator", action="append", default=[], help="decide: name=path of N1, N2 and, if in the rule, N3 predictions")
    parser.add_argument("--n", type=int, help="oc: an episode count other than the plan's design")
    parser.add_argument("--plan", type=Path, help="decide, oc: the census_plan file whose design rule picks n")
    parser.add_argument("--rho-x-label", default="1.0", choices=[str(r) for r in RHO_X_GRID], help="oc: the rho_x column of the plan")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    try:
        base_map = json.loads(args.base_map.read_text(encoding="utf-8"))
        cfg = json.loads(args.settings.read_text(encoding="utf-8"))
        table = json.loads(args.table.read_text(encoding="utf-8"))
        if args.command in ("plan", "oc"):
            check_map(base_map, args.base_map.name, BASE_SETTING)
            state = prepare(table, cfg, base_map)
            _init(state)
            if args.command == "oc" and not args.plan:
                raise ValueError("oc needs --plan")
            return cmd_plan(args, state) if args.command == "plan" else cmd_oc(args, state)
        if not (args.rerun and args.spent and args.column and args.plan):
            raise ValueError("decide needs --rerun, --spent, --column and --plan")
        if args.n is not None:
            raise ValueError("decide takes its n from the plan's design rule; --n is for oc only")
        return cmd_decide(args, base_map, cfg, table)
    except (KeyError, ValueError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    sys.exit(main())
