"""Horizon ablations: the net shift of Claim A's placed crossings from horizon 40.

    python figures/ablation_horizon_shift.py calibrate [--workers 28]
    python figures/ablation_horizon_shift.py analyse

Implements the analysis rule adopted in decisions/2026-11-28.md ("the analysis rule,
revision 4"). `calibrate` reads only run 1's horizon-40 dev map and writes the zero-shift
calibration; `analyse` reads the horizon-40, -20 and -80 dev maps and the calibration and
writes the analysis. Each output is written once, with exclusive create; nothing under
runs/ is rewritten. Crossings come from the pinned scorer's `crossing()`; the placement
restates `line_error()`'s, and figures/test_ablation_horizon_shift.py checks the two agree.
"""

import argparse
import hashlib
import json
import math
import multiprocessing
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT / "experiments" / "score_phase_predictions.py"
SCORER_SHA256 = "53c2f6ca5d4ce115d09a984bcc6395f8f158df59fcce361abbafdbd86ae65624"
SWEEP = ROOT / "experiments" / "sweep_phase_diagram.py"  # holds CONTRASTS, which the scorer imports
SWEEP_SHA256 = "5d964989fe715cc63ed30ea4a5bc22775e5c2fa093c1b826db41f497ac423bb8"
REPORTS = {  # horizon: (path, SHA-256, the commit it ran at; the code-path diff between the two commits is empty)
    40: ("runs/phase/phase_20261127_195120_15916.json", "23f4eba01de5bcef4d65f7a5550f4ae30ad8130c6282b1e8f74245c688ee3f2b",
         "32485a9566378da0eafa58925a1524fa6059666d"),
    20: ("runs/phase/phase_20261128_044009_41932.json", "18c08d7138cfe9de87b5052a6e9beeeeabf0557552791cd4732debe1d36b631d",
         "32485a9566378da0eafa58925a1524fa6059666d"),
    80: ("runs/phase/phase_20261128_051249_5276.json", "917a7350fcaca02492e19b0bbca52e26ef23b2ff9eaedc52da8336ce004471b4",
         "c50ce3fdd058dc3a7c5073851ae15196b58ceb60"),
}  # fmt: skip
CALIBRATION_OUT = "runs/ablation/2026-11-28-horizon-shift-calibration.json"
ANALYSIS_OUT = "runs/ablation/2026-11-28-horizon-shift.json"
CONTRAST = "planned_once_minus_greedy"
BEYOND = 1
DELAYS = (0, 1, 2, 4, 8)
LAMS = (0.0, 0.5, 0.8, 0.95)
SIGMAS = (0.0, 0.1, 0.2, 0.4)
EPISODES = 40
RESAMPLES = 10000
BOOT_SEED = 0
CALIBRATION_SEED = 1
REPLICATES = 2000
RHOS = (0.5, math.sqrt(0.5), 1.0, math.sqrt(2.0), 2.0)
COUPLINGS = ("independent", "partial", "same")
PRIMARY_Q = (1.25, 98.75)  # Bonferroni over two horizons, nominal family-wise 95%
MARGINAL_Q = (2.5, 97.5)
WITHHOLD_COUNT = 50  # more than 50 of 2000 (2.5%, twice the nominal 1.25% per direction) withholds that direction
GATE_RANGE = (0.5, 2.0)
GATE_MIN_LINES = 10
INSIDE_AT_40 = ((2, 0.8), (4, 0.0), (4, 0.5), (4, 0.8), (8, 0.0), (8, 0.5), (8, 0.8))
NO_BRACKET = (0, 0.0)
CONDITION_PHRASES = {
    "outside": "T_h lay outside its own interval",
    "withheld": "the zero-shift calibration withheld this direction",
    "no_calibration": "the calibration file was incomplete or made from other inputs",
    "ratio": "the noise ratio at horizon h, ρ_obs = {r}, lay outside [0.5, 2]",
    "few_lines": "fewer than 10 gate lines were usable",
}
LINES = tuple((delay, lam) for delay in DELAYS for lam in LAMS)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scorer():
    """The pinned scorer, imported only after its hash and that of the sweep it takes CONTRASTS from are checked."""
    for path, pin in ((SCORER, SCORER_SHA256), (SWEEP, SWEEP_SHA256)):
        if file_hash(path) != pin:
            raise SystemExit(f"{path} does not hash to its pin {pin}")
    sys.path.insert(0, str(SCORER.parent))
    try:
        import score_phase_predictions
    finally:
        sys.path.remove(str(SCORER.parent))
    if score_phase_predictions.CONTRASTS[CONTRAST] != ("planned-once", "greedy"):
        raise SystemExit(f"{CONTRAST} is not planned-once minus greedy")
    return score_phase_predictions


SP = _scorer()
GRID = np.array(SIGMAS)
LOW, HIGH = float(GRID[GRID > 0].min()), float(GRID.max())


def place(crossing_at: float | None, sign_at_max: int) -> float:
    """Claim A's placement of a crossing, as line_error() places it (score_phase_predictions.py:114-119)."""
    if crossing_at is None:
        return LOW if sign_at_max == BEYOND else HIGH
    return min(max(crossing_at, LOW), HIGH)


def unclamped(crossing_at: float | None, sign_at_max: int) -> float:
    """The crossing censored only to the grid's range [0, 0.4]: 0 if positive at every nonzero mean, 0.4 if it does not end positive."""
    if crossing_at is None:
        return 0.0 if sign_at_max == BEYOND else HIGH
    return float(crossing_at)


# ---------------------------------------------------------------- inputs

def load_report(horizon: int) -> dict:
    """A horizon's report, refused unless its hash, tier, horizon, git state and shape are as the rule requires."""
    rel, expected, commit = REPORTS[horizon]
    path = ROOT / rel
    if file_hash(path) != expected:
        raise SystemExit(f"{rel} does not hash to {expected}")
    report = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if report["git"]["commit"] != commit:
        problems.append(f"git.commit is {report['git']['commit']}, not {commit}")
    if report["args"]["tier"] != "dev":
        problems.append("tier is not dev")
    if report["instance"]["horizon_quarters"] != horizon:
        problems.append(f"horizon_quarters is {report['instance']['horizon_quarters']}, not {horizon}")
    if report["git"]["dirty"] is not False or report["git"]["untracked_code"]:
        problems.append("git state is dirty or has untracked code")
    if len(report["results"]) != 480:
        problems.append(f"{len(report['results'])} results, not 480")
    if any(len(r["expected_failure_rate"]) != EPISODES or not all(math.isfinite(v) for v in r["expected_failure_rate"]) for r in report["results"]):
        problems.append(f"a result does not hold {EPISODES} finite values")
    if problems:
        raise SystemExit(f"{rel}: " + "; ".join(problems))
    return report


def setup_of(report: dict) -> dict:
    """Everything that defines a line, which the rule requires to be identical across the three reports."""
    cells = {(r["delay"], r["lam"]) : set() for r in report["results"]}
    for r in report["results"]:
        cells[(r["delay"], r["lam"])].add(r["sigma"])
    return {
        "kappa": report["instance"]["kappa"], "delta": report["instance"]["delta"],
        "class_sizes": report["args"]["class_sizes"], "delays": sorted({r["delay"] for r in report["results"]}),
        "lams": sorted({r["lam"] for r in report["results"]}), "sigma_grid": {f"{k}": sorted(v) for k, v in sorted(cells.items())},
        "policies": report["policies"], "evaluation_episode_seeds": report["evaluation_episode_seeds"],
        "episodes": report["args"]["episodes"],
    }  # fmt: skip


def check_alike(reports: dict[int, dict]) -> None:
    """Refuse unless the reports agree on every line-defining field and are distinct reports."""
    setups = {h: setup_of(r) for h, r in reports.items()}
    first = setups[40]
    if first["delays"] != list(DELAYS) or first["lams"] != list(LAMS) or any(v != list(SIGMAS) for v in first["sigma_grid"].values()):
        raise SystemExit("the horizon-40 report's grid is not the rule's")
    for h, setup in setups.items():
        if setup != first:
            raise SystemExit(f"the horizon-{h} report differs from horizon 40 in {sorted(k for k in setup if setup[k] != first[k])}")
    launch_ids = [r["launch_id"] for r in reports.values()]
    if len(set(launch_ids)) != len(launch_ids):
        raise SystemExit("the same report was given for two horizons")


def contrast_array(report: dict) -> np.ndarray:
    """Per-episode contrast, shape (20 lines, 4 sigmas, 40 episodes), lines in LINES order, from the pinned measured_lines()."""
    lines, episodes = SP.measured_lines([report], CONTRAST)
    if episodes != EPISODES:
        raise SystemExit(f"{episodes} episodes, not {EPISODES}")
    by_line = {(key[3], key[4]): value for key, value in lines.items()}
    out = np.empty((len(LINES), len(SIGMAS), EPISODES))
    for i, line in enumerate(LINES):
        sigmas, values = by_line[line]
        if tuple(sigmas) != SIGMAS:
            raise SystemExit(f"line {line} has sigmas {tuple(sigmas)}, not {SIGMAS}")
        out[i] = values
    return out


# ---------------------------------------------------------------- crossings over resamples

def boot_draws() -> np.ndarray:
    return np.random.default_rng(BOOT_SEED).integers(EPISODES, size=(RESAMPLES, EPISODES))


def placements(x: np.ndarray, draws: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Placed and unclamped crossings per line: shape (20,) at the full means if draws is None, else (resamples, 20)."""
    def one(means: np.ndarray) -> tuple[list[float], list[float]]:
        placed, free = [], []
        for row in means:
            found = SP.crossing(GRID, row, BEYOND)
            placed.append(place(*found))
            free.append(unclamped(*found))
        return placed, free

    if draws is None:
        p, u = one(x.mean(axis=2))
        return np.array(p), np.array(u)
    placed = np.empty((len(draws), x.shape[0]))
    free = np.empty((len(draws), x.shape[0]))
    for r, idx in enumerate(draws):
        placed[r], free[r] = one(x[:, :, idx].mean(axis=2))
    return placed, free


def verdict(t: float, lo: float, hi: float) -> str:
    """Steps 1-3 of the rule without the calibration and gate conditions: a strict exclusion with the point inside its interval."""
    inside = lo <= t <= hi
    if lo > 0 and t > 0 and inside:
        return "larger"
    if hi < 0 and t < 0 and inside:
        return "smaller"
    return "not distinguishable"


def excludes(point: float, lo: float, hi: float) -> bool:
    return (lo > 0 or hi < 0) and lo <= point <= hi


def gate_ratio(xa: np.ndarray, xb: np.ndarray) -> tuple[float | None, int]:
    """ρ_obs: the median over gate lines of q_B / q_A, q = SD_pool / |Δ| over the horizon-40 bracket; and the usable line count."""
    ratios = []
    for i, line in enumerate(LINES):
        if line == NO_BRACKET:
            continue
        lo_s, hi_s = (1, 2) if line in INSIDE_AT_40 else (0, 1)
        qs = []
        for x in (xa, xb):
            delta = x[i, hi_s].mean() - x[i, lo_s].mean()
            sd_pool = math.sqrt((x[i, lo_s].std(ddof=1) ** 2 + x[i, hi_s].std(ddof=1) ** 2) / 2)
            if delta == 0 or sd_pool == 0:
                break
            qs.append(sd_pool / abs(delta))
        else:
            ratios.append(qs[1] / qs[0])
    return (float(np.median(ratios)) if ratios else None), len(ratios)


def correlation(xa: np.ndarray, xb: np.ndarray) -> float | None:
    """c(h): per gate line, the Pearson correlation over episodes at each bracket cell, averaged over the two; the median over lines."""
    per_line = []
    for i, line in enumerate(LINES):
        if line == NO_BRACKET:
            continue
        cells = (1, 2) if line in INSIDE_AT_40 else (0, 1)
        rs = [float(np.corrcoef(xa[i, s], xb[i, s])[0, 1]) for s in cells if xa[i, s].std() > 0 and xb[i, s].std() > 0]
        if rs:
            per_line.append(sum(rs) / len(rs))
    return float(np.median(per_line)) if per_line else None


def score_pair(xa: np.ndarray, xb: np.ndarray, draws: np.ndarray) -> dict:
    """The rule's quantities for report B (horizon h) against report A (horizon 40), on lines arrays of per-episode contrasts."""
    pa0, ua0 = placements(xa, None)
    pb0, ub0 = placements(xb, None)
    pa, ua = placements(xa, draws)
    pb, ub = placements(xb, draws)
    return pair_from_placements(pa0, ua0, pb0, ub0, pa, ua, pb, ub)


def pair_from_placements(pa0, ua0, pb0, ub0, pa, ua, pb, ub) -> dict:
    s0 = np.log(pb0) - np.log(pa0)
    s = np.log(pb) - np.log(pa)
    t0, t = float(s0.mean()), s.mean(axis=1)
    lo, hi = (float(v) for v in np.percentile(t, PRIMARY_Q))
    u0, u = float((ub0 - ua0).mean()), (ub - ua).mean(axis=1)
    u_lo, u_hi = (float(v) for v in np.percentile(u, MARGINAL_Q))
    return {"T": t0, "T_interval": [lo, hi], "verdict": verdict(t0, lo, hi), "U": u0, "U_interval": [u_lo, u_hi],
            "U_excludes": "larger" if excludes(u0, u_lo, u_hi) and u0 > 0 else "smaller" if excludes(u0, u_lo, u_hi) and u0 < 0 else None,
            "s_point": s0, "s_resamples": s}  # fmt: skip


# ---------------------------------------------------------------- calibration

def calibration_draws() -> list[tuple[float, str, np.ndarray]]:
    """Every replicate's (π_A, π_B, π_C), drawn from one default_rng(1) in the rule's order of configurations."""
    rng = np.random.default_rng(CALIBRATION_SEED)
    out = []
    for rho in RHOS:
        for coupling in COUPLINGS:
            if coupling == "same" and rho == 1.0:
                continue
            draws = np.empty((REPLICATES, 3, EPISODES), dtype=np.int64)
            for k in range(REPLICATES):
                draws[k, 0] = rng.integers(EPISODES, size=EPISODES)
                draws[k, 1] = rng.integers(EPISODES, size=EPISODES)
                draws[k, 2] = rng.integers(EPISODES, size=EPISODES)
            out.append((rho, coupling, draws))
    return out


def synthetic_pair(mu: np.ndarray, d: np.ndarray, rho: float, coupling: str, pis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Report A = μ + d at π_A; report B = μ + ρ e_B, with e_B set by the coupling; draws shared across cells."""
    pa, pb, pc = pis
    xa = mu[:, :, None] + d[:, :, pa]
    if coupling == "independent":
        e = d[:, :, pb]
    elif coupling == "partial":
        e = math.sqrt(0.5) * d[:, :, pa] + math.sqrt(0.5) * d[:, :, pc]
    else:
        e = d[:, :, pa]
    return xa, mu[:, :, None] + rho * e


_WORKER: dict = {}


def _init_worker(mu: np.ndarray, d: np.ndarray, draws: np.ndarray) -> None:
    _WORKER.update(mu=mu, d=d, draws=draws)


def _replicate(job: tuple[float, str, np.ndarray]) -> tuple[str, str | None, float | None]:
    rho, coupling, pis = job
    xa, xb = synthetic_pair(_WORKER["mu"], _WORKER["d"], rho, coupling, pis)
    result = score_pair(xa, xb, _WORKER["draws"])
    ratio, _ = gate_ratio(xa, xb)
    return result["verdict"], result["U_excludes"], ratio


def binomial_sf(k: int, n: int, p: float) -> float:
    """P(X > k) for X ~ Binomial(n, p), exact."""
    def log_pmf(x: int) -> float:
        return math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(n - x + 1) + x * math.log(p) + (n - x) * math.log1p(-p)
    return float(sum(math.exp(log_pmf(x)) for x in range(k + 1, n + 1)))


def clopper_pearson(k: int, n: int) -> list[float]:
    """Exact 95% interval for a binomial proportion: P(X >= k | lower) = 0.025 and P(X <= k | upper) = 0.025, by bisection."""
    lower, upper = 0.0, 1.0
    if k > 0:  # P(X >= k | p) rises with p
        a, b = 0.0, 1.0
        for _ in range(60):
            m = (a + b) / 2
            a, b = (m, b) if binomial_sf(k - 1, n, m) < 0.025 else (a, m)
        lower = (a + b) / 2
    if k < n:  # P(X <= k | p) falls with p
        a, b = 0.0, 1.0
        for _ in range(60):
            m = (a + b) / 2
            a, b = (a, m) if 1.0 - binomial_sf(k, n, m) < 0.025 else (m, b)
        upper = (a + b) / 2
    return [lower, upper]


def git_state() -> dict:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    script = Path(__file__).resolve().relative_to(ROOT).as_posix()
    return {"commit": run("rev-parse", "HEAD"), "script": script, "script_sha256": file_hash(Path(__file__).resolve()),
            "script_status": run("status", "--porcelain", "--", script) or "committed, unmodified"}  # fmt: skip


def write_once(rel: str, payload: dict) -> None:
    """Write the output with exclusive create, after checking the script that ran is the one recorded at the start."""
    if file_hash(Path(__file__).resolve()) != payload["git"]["script_sha256"]:
        raise SystemExit(f"{payload['git']['script']} changed while it ran; nothing written")
    out = ROOT / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"written {rel}")


def calibrate(workers: int) -> int:
    if (ROOT / CALIBRATION_OUT).exists():
        raise SystemExit(f"{CALIBRATION_OUT} exists; nothing under runs/ is rewritten")
    state = git_state()
    r40 = load_report(40)
    x40 = contrast_array(r40)
    mu = x40.mean(axis=2)
    d = x40 - mu[:, :, None]
    configs = calibration_draws()
    jobs = [(rho, coupling, pis[k]) for rho, coupling, pis in configs for k in range(REPLICATES)]
    with multiprocessing.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(mu, d, boot_draws())) as pool:
        results = pool.map(_replicate, jobs, chunksize=20)
    summary = []
    for c, (rho, coupling, _) in enumerate(configs):
        block = results[c * REPLICATES:(c + 1) * REPLICATES]
        row = {"rho": rho, "coupling": coupling, "replicates": REPLICATES}
        for direction in ("larger", "smaller"):
            count = sum(v == direction for v, _, _ in block)
            u_count = sum(u == direction for _, u, _ in block)
            row[direction] = {"count": count, "rate": count / REPLICATES, "clopper_pearson_95": clopper_pearson(count, REPLICATES),
                              "withholds": count > WITHHOLD_COUNT,
                              "U_count": u_count, "U_rate": u_count / REPLICATES, "U_clopper_pearson_95": clopper_pearson(u_count, REPLICATES)}  # fmt: skip
        ratios = [r for _, _, r in block if r is not None]
        row["rho_obs_median"] = float(np.median(ratios)) if ratios else None
        row["rho_obs_share_outside_gate"] = sum(not GATE_RANGE[0] <= r <= GATE_RANGE[1] for r in ratios) / len(ratios) if ratios else None
        row["rho_obs_replicates"] = len(ratios)
        summary.append(row)
    payload = {
        "rule": "decisions/2026-11-28.md, the analysis rule, revision 4 (adopted)",
        "label": "ablation, exploratory, dev tier, not preregistered",
        "inputs": {"R40": {"path": REPORTS[40][0], "sha256": REPORTS[40][1]}, "scorer_sha256": SCORER_SHA256},
        "boot": {"seed": BOOT_SEED, "resamples": RESAMPLES}, "calibration_seed": CALIBRATION_SEED, "replicates": REPLICATES,
        "configurations": summary,
        "withhold": {direction: any(row[direction]["withholds"] for row in summary) for direction in ("larger", "smaller")},
        "withhold_rule": f"a direction is withheld at both horizons if its count exceeds {WITHHOLD_COUNT} of {REPLICATES} in any configuration",
        "binomial_detection": {f"{p}": binomial_sf(WITHHOLD_COUNT, REPLICATES, p) for p in (0.0125, 0.025, 0.03125, 0.0375, 0.05)},
        "binomial_any_false_withhold_28": 1 - (1 - binomial_sf(WITHHOLD_COUNT, REPLICATES, 0.0125)) ** 28,
        "conditioning_note": "report A is a fresh resample of R40 here; the analysis holds R40 fixed at its point",
        "workers": workers, "git": state, "complete": True,
    }  # fmt: skip
    write_once(CALIBRATION_OUT, payload)
    return 0


def configuration_list() -> list[list]:
    return [[rho, coupling] for rho in RHOS for coupling in COUPLINGS if not (coupling == "same" and rho == 1.0)]


# ---------------------------------------------------------------- analysis

def load_calibration() -> dict | None:
    """This rule's calibration, or None (no direction can be stated) if it is incomplete or was made from other inputs."""
    path = ROOT / CALIBRATION_OUT
    if not path.exists():
        raise SystemExit(f"{CALIBRATION_OUT} does not exist; the calibration runs before the analysis")
    calibration = json.loads(path.read_text(encoding="utf-8"))
    recorded = {
        "complete": calibration.get("complete"),
        "R40": calibration.get("inputs", {}).get("R40", {}).get("sha256"),
        "scorer": calibration.get("inputs", {}).get("scorer_sha256"),
        "boot": calibration.get("boot"), "calibration_seed": calibration.get("calibration_seed"),
        "replicates": calibration.get("replicates"),
        "configurations": [[row.get("rho"), row.get("coupling")] for row in calibration.get("configurations", [])],
    }  # fmt: skip
    expected = {"complete": True, "R40": REPORTS[40][1], "scorer": SCORER_SHA256, "boot": {"seed": BOOT_SEED, "resamples": RESAMPLES},
                "calibration_seed": CALIBRATION_SEED, "replicates": REPLICATES, "configurations": configuration_list()}  # fmt: skip
    return calibration if recorded == expected else None


def horizon_result(h: int, x40, xh, p40, u40, p40_0, u40_0, ph, uh, ph_0, uh_0, calibration) -> dict:
    pair = pair_from_placements(p40_0, u40_0, ph_0, uh_0, p40, u40, ph, uh)
    lo, hi = pair["T_interval"]
    ratio, usable = gate_ratio(x40, xh)
    failing = []
    base = pair["verdict"]
    excluded = lo > 0 or hi < 0
    if excluded and not lo <= pair["T"] <= hi:
        failing.append(CONDITION_PHRASES["outside"])
    direction = "larger" if lo > 0 else "smaller" if hi < 0 else None
    if excluded:
        if calibration is None:
            failing.append(CONDITION_PHRASES["no_calibration"])
        elif calibration["withhold"][direction]:
            failing.append(CONDITION_PHRASES["withheld"])
        if usable < GATE_MIN_LINES:
            failing.append(CONDITION_PHRASES["few_lines"])
        elif not GATE_RANGE[0] <= ratio <= GATE_RANGE[1]:
            failing.append(CONDITION_PHRASES["ratio"].format(r=f"{ratio:.3g}"))
    final = base if base != "not distinguishable" and not failing else "not distinguishable"
    s0, s = pair["s_point"], pair["s_resamples"]
    s_int = np.percentile(s, MARGINAL_Q, axis=0)
    alike = [bool(ph_0[i] == p40_0[i] and ph_0[i] in (LOW, HIGH)) for i in range(len(LINES))]
    zero_interval = [bool(s_int[0, i] == 0 and s_int[1, i] == 0) for i in range(len(LINES))]
    inside = [LINES.index(line) for line in INSIDE_AT_40]
    m7 = s[:, inside].mean(axis=1)
    return {
        "horizon": h, "T": pair["T"], "T_interval_97_5": pair["T_interval"], "verdict": final,
        "verdict_before_conditions": base, "failing_conditions": failing if excluded else [],
        "gate": {"rho_obs": ratio, "usable_lines": usable, "passes": usable >= GATE_MIN_LINES and GATE_RANGE[0] <= ratio <= GATE_RANGE[1]},
        "correlation_c": correlation(x40, xh),
        "placed_alike_point_k": sum(alike), "zero_interval_m": sum(zero_interval),
        "U": pair["U"], "U_interval_95": pair["U_interval"],
        "mean_s_inside_7": float(s0[inside].mean()), "mean_s_inside_7_interval_95": [float(v) for v in np.percentile(m7, MARGINAL_Q)],
        "placement_counts": {"at_0.1": int(sum(ph_0 == LOW)), "inside": int(sum((ph_0 > LOW) & (ph_0 < HIGH))), "at_0.4": int(sum(ph_0 == HIGH))},
        "per_line": [{"delay": line[0], "lam": line[1], f"c_{h}": float(ph_0[i]), "s": float(s0[i]),
                      "s_interval_95": [float(s_int[0, i]), float(s_int[1, i])], "placed_alike_point": alike[i],
                      "interval_exactly_zero": zero_interval[i]} for i, line in enumerate(LINES)],
    }  # fmt: skip


def analyse() -> int:
    if (ROOT / ANALYSIS_OUT).exists():
        raise SystemExit(f"{ANALYSIS_OUT} exists; nothing under runs/ is rewritten")
    state = git_state()
    calibration = load_calibration()
    reports = {h: load_report(h) for h in (40, 20, 80)}
    check_alike(reports)
    x = {h: contrast_array(r) for h, r in reports.items()}
    draws = boot_draws()
    point = {h: placements(x[h], None) for h in x}
    boot = {h: placements(x[h], draws) for h in x}
    results = [horizon_result(h, x[40], x[h], boot[40][0], boot[40][1], point[40][0], point[40][1],
                              boot[h][0], boot[h][1], point[h][0], point[h][1], calibration) for h in (20, 80)]  # fmt: skip
    d80_20 = np.log(boot[80][0]) - np.log(boot[20][0])
    d80_20_point = float((np.log(point[80][0]) - np.log(point[20][0])).mean())
    payload = {
        "rule": "decisions/2026-11-28.md, the analysis rule, revision 4 (adopted)",
        "label": "ablation, exploratory, dev tier, not preregistered",
        "inputs": {f"R{h}": {"path": REPORTS[h][0], "sha256": REPORTS[h][1]} for h in REPORTS} | {"scorer_sha256": SCORER_SHA256},
        "calibration": {"path": CALIBRATION_OUT, "sha256": file_hash(ROOT / CALIBRATION_OUT),
                        "matches_this_rule": calibration is not None},
        "boot": {"seed": BOOT_SEED, "resamples": RESAMPLES, "primary_percentiles": list(PRIMARY_Q), "marginal_percentiles": list(MARGINAL_Q)},
        "c_40_per_line": [{"delay": line[0], "lam": line[1], "c_40": float(point[40][0][i])} for i, line in enumerate(LINES)],
        "placement_counts_40": {"at_0.1": int(sum(point[40][0] == LOW)), "inside": int(sum((point[40][0] > LOW) & (point[40][0] < HIGH))),
                                "at_0.4": int(sum(point[40][0] == HIGH))},
        "horizons": results,
        "mean_log_c80_minus_log_c20": d80_20_point,
        "mean_log_c80_minus_log_c20_interval_95": [float(v) for v in np.percentile(d80_20.mean(axis=1), MARGINAL_Q)],
        "git": state,
    }  # fmt: skip
    write_once(ANALYSIS_OUT, payload)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    cal = sub.add_parser("calibrate", help="zero-shift calibration on the horizon-40 map alone")
    cal.add_argument("--workers", type=int, default=28)
    sub.add_parser("analyse", help="the analysis of horizons 20 and 80 against 40")
    args = parser.parse_args()
    return calibrate(args.workers) if args.mode == "calibrate" else analyse()


if __name__ == "__main__":
    sys.exit(main())
