"""Claim S certification: the exact long-run sampled-minus-mixed gap of the open-loop mean-field model, enclosed in an
interval that contains it with certainty, by enumerating every recent draw history. No seeds and no Monte Carlo.

    python experiments/claim_s_certify.py predict --cells experiments/cells/2026-12-07-claim-s-certify-cells.json
    python experiments/claim_s_certify.py certify --predictions runs/sampling/claim_s_certify_predictions_<id>.json
    python experiments/claim_s_certify.py score   runs/sampling/claim_s_certify_<id>.json
    python experiments/claim_s_certify.py check   --report runs/sampling/claim_s_fresh_<id>.json --cells D01 D04

The gap G is that of experiments/claim_s_fresh.py and experiments/sampling_vs_mixing.py:long_run: the stationary
expected conditional failure sum_a p_a F_a(r_0) when one drug is drawn per quarter, iid from p, minus sum_a p_a F_a(r*),
the failure of p applied every quarter. Premises and derivations: pending/2026-11-30-claim-s-proof-note.md; the
enclosure lemma, the error bound and the rules: pending/2026-12-07-claim-s-certified-signs.md.

Enclosure. In the infinite-past solution (proof note Lemma 2.1, delay 0, which Remark 2.3 shows changes nothing in the
stationary law) pi_t = lam pi_{t-1} + (1 - lam) C[a_t] and r_{t+1} = f(r_t, pi_t), f(r, x) = r + kappa x (1 - r) - delta r,
componentwise. Fix the n most recent draws a_{-n}, ..., a_{-1}. Everything earlier enters r_0 only through
pi_{-n-1, j}, which lies in [lo_j, hi_j] = [min_a C_aj, max_a C_aj], and r_{-n, j}, which lies in
[r*_j(lo_j), r*_j(hi_j)] because f(., x) maps that interval into itself for every x in [lo_j, hi_j]. Under
kappa_j max_a C_aj + delta_j <= 1, r_{0, j} is nondecreasing in the starting pi_j and r_j (proof note Lemma 3.1), and
F_a is nondecreasing in every r_j, so running the same n draws from the low corner and from the high corner gives
F_a(r_lo) <= F_a(r_0) <= F_a(r_hi) on every path. Averaging over all A^n histories with their probabilities:

    G_lo = E_n[sum_a p_a F_a(r_lo)] - sum_a p_a F_a(r*)  <=  G  <=  E_n[sum_a p_a F_a(r_hi)] - sum_a p_a F_a(r*) = G_hi

The certified interval is [G_lo - e, G_hi + e], with e from float_error_bound: a standard-model rounding bound that
also counts the rounding of every decimal parameter to binary, so the interval certifies the instance as written in the
cell file. Sums over histories use math.fsum (correctly rounded). A third run, from the mixed state (r*, cbar), gives
G_mid, the depth-n value from that start, which lies between G_lo and G_hi and is not scored. The width shrinks like
max_j(s_j, lam)^n (times n when s_j = lam), s_j = 1 - delta_j - kappa_j lo_j; apriori_width bounds it before anything
is enumerated:

    width <= sum_j cbar_j [s_j^n (r*_j(hi_j) - r*_j(lo_j)) + kappa_j (hi_j - lo_j) sum_{m<n} s_j^(n-1-m) lam^(m+1)]

At lam = 0 the gap has an exact finite closure (proof note Proposition 8.4); exact_gap_lam0_rational evaluates it in
rational arithmetic on the decimal inputs, so its sign is certain.

Predict fixes, per instance and before any enclosure: delta (the slowest rung of the cell file's delta_ladder at which
every signed point is powered, else the fastest rung), the depth n (largest with A^n <= MAX_LEAVES), the points (two
drugs: lam 0, 0.5 lam_root, lam_root and 2 lam_root, lam_root being claim_s_fresh.lam_root, the first sign change of G2;
broad drug: the exact lam = 0 value and 0.5 lam_root), the a priori width, the float bound, and each signed point's
resolution ratio |G2| / (width + 2 e); a signed point below RESOLUTION_TARGET is unpowered and is not scored. Predict
never computes the broad-drug instance's exact lam = 0 value, which is what H3 scores.

Certify encloses every point, then, on a two-drug instance whose low and high points are certified with opposite
signs, bisects in lam from the lam_root point: each midpoint certified > 0 or < 0 halves a bracket whose ends carry
certified opposite signs, so the bracket contains at least one zero of G (G is continuous in lam, Corollary 8.3). It
stops at a width of bisect_tolerance x lam_root, at an unresolved midpoint, or after bisect_max_steps.

Rules (score). A point is positive or negative when its certified interval excludes 0, else unresolved.
  consistency  every two-drug lam = 0 interval contains the exact closure value. A failure means the code is wrong, and
               nothing else is scored.
  H1           per two-drug instance with both signed points powered: pass when G is certified > 0 at 0.5 lam_root and
               < 0 at 2 lam_root; fail otherwise (an opposite sign, or a powered point left unresolved, which means
               |G| < |G2| / RESOLUTION_TARGET there). Family: fail if any instance fails, pass if none fails and at least
               H1_MIN_PASS pass, inconclusive otherwise.
  H2           per instance: G(lam_root) certified < 0 ("below", predicted from Proposition 9.3 (iii)), > 0 ("above"),
               or unresolved. Family: fail if any instance is "above", pass if every resolved instance is "below" and at
               least H1_MIN_PASS resolve, inconclusive otherwise.
  zero         per instance with a certified bracket: the bracket and its ratio to lam_root; a measurement, no verdict.
  H3           the broad-drug instance's exact lam = 0 gap: pass when > 0, fail otherwise.
  H3b          the broad-drug instance at 0.5 lam_root, if powered: agrees with sign(G2), or disagrees (an opposite sign
               or unresolved).
"""

import argparse
import itertools
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claim_s_fresh import check_instance, exact_gap_lam0, lam_root, moments, predictions_match, second_order_parts, sha256, support_class  # noqa: E402
from train_agent import ROOT, git_state, launch_arguments, record_launch  # noqa: E402

REPORT_SCHEMA = 1
MAX_LEAVES = 2**24  # histories enumerated per point
LEAF_CHUNK = 2**20  # histories held in memory at once
RESOLUTION_TARGET = 20.0  # |G2| over (a priori width + 2 float bounds) for a signed point to count as powered
H1_MIN_PASS = 4  # of the six two-drug instances
UNIT_ROUNDOFF = 2.0**-53


def write_new(path: Path, document: dict) -> None:
    """Serialise first, then create the file (noclobber): nothing under runs/ is rewritten, and an encoding error leaves
    no partial file behind."""
    text = json.dumps(document, indent=2)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


# ----------------------------------------------------------------------------------------------------------------------
# Instances


def instance_arrays(inst: dict, delta: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """C (A, M), p (A,), kappa (M,), delta (M,), scalar rates broadcast; delta from the argument when given."""
    C = np.asarray(inst["C"], dtype=np.float64)
    p = np.asarray(inst["p"], dtype=np.float64)
    M = C.shape[1]
    kappa = np.broadcast_to(np.asarray(inst["kappa"], dtype=np.float64), (M,)).copy()
    delta = np.broadcast_to(np.asarray(inst["delta"] if delta is None else delta, dtype=np.float64), (M,)).copy()
    check_instance(C, p, kappa, delta)
    return C, p, kappa, delta


def depth_for(n_drugs: int) -> int:
    """Largest n with n_drugs^n <= MAX_LEAVES."""
    n = 0
    while n_drugs ** (n + 1) <= MAX_LEAVES:
        n += 1
    return n


def fresh(value: float, seen: list[float], distance: float) -> bool:
    return all(abs(value - s) >= distance for s in seen)


def check_freshness(inst: dict, spec: dict) -> None:
    d = spec["min_distance"]
    kappa = np.atleast_1d(inst["kappa"]).tolist()
    if not all(fresh(k, spec["seen_kappas"], d) for k in kappa) or not all(fresh(x, spec["seen_deltas"], d) for x in spec["delta_ladder"]):
        raise ValueError(f"instance {inst['id']}: a rate lies within {d} of a seen rate")
    if inst["family"] == "two_drug" and not fresh(inst["rho"], spec["seen_two_drug_rhos"], d):
        raise ValueError(f"instance {inst['id']}: rho lies within {d} of a seen two-drug rho")
    if inst["family"] == "broad_drug" and not fresh(inst["b"], spec["seen_broad_drug_entries"], d):
        raise ValueError(f"instance {inst['id']}: the broad entry lies within {d} of a seen one")


# ----------------------------------------------------------------------------------------------------------------------
# Enclosure


def stationary(x: np.ndarray, kappa: np.ndarray, delta: np.ndarray) -> np.ndarray:
    return kappa * x / (kappa * x + delta)


def mean_failure(r: np.ndarray, C: np.ndarray, p: np.ndarray) -> np.ndarray:
    """sum_a p_a F_a(r) for r of shape (..., M), one drug at a time to bound memory."""
    out = np.zeros(r.shape[:-1])
    for a in range(C.shape[0]):
        out += p[a] * (1.0 - np.prod(1.0 - C[a] * r, axis=-1))
    return out


def corners(C: np.ndarray, p: np.ndarray, kappa: np.ndarray, delta: np.ndarray) -> dict:
    """Starting pressure and resistance of the low corner, the high corner and the mixed state, stacked (3, M)."""
    lo, hi = C.min(0), C.max(0)
    cbar, _ = moments(C, p)
    pi0 = np.stack([lo, hi, cbar])
    return {"pi0": pi0, "r0": stationary(pi0, kappa, delta), "lo": lo, "hi": hi, "cbar": cbar}


def apriori_width(C: np.ndarray, p: np.ndarray, kappa: np.ndarray, delta: np.ndarray, lam: float, n: int) -> float:
    """Upper bound on G_hi - G_lo at depth n, from the contraction of the corner difference (module docstring)."""
    c = corners(C, p, kappa, delta)
    s = 1.0 - delta - kappa * c["lo"]
    tail = sum(s ** (n - 1 - m) * lam ** (m + 1) for m in range(n))
    dr = s**n * (c["r0"][1] - c["r0"][0]) + kappa * (c["hi"] - c["lo"]) * tail
    return float(c["cbar"] @ dr)


def chunking(n_drugs: int, n: int) -> tuple[int, int, int]:
    """(prefix draws, suffix draws expanded breadth-first, number of chunks)."""
    suffix = 0
    while suffix < n and n_drugs ** (suffix + 1) <= LEAF_CHUNK:
        suffix += 1
    prefix = n - suffix
    return prefix, suffix, n_drugs**prefix


def float_error_bound(n: int, n_drugs: int, n_mech: int) -> float:
    """Bound on |computed - exact| for each enclosure end, for the decimal instance of the cell file.

    Standard model: every operation is correctly rounded, |fl(x op y) - x op y| <= u |x op y|, and every quantity here
    lies in [0, 2], so one rounding costs at most 2u. Each decimal parameter's rounding to binary is at most one more
    rounding where it is used. Per quarter the pressure update costs at most 8u (four operations, two parameters) and,
    being a convex combination, never amplifies its error; the resistance update costs at most 20u (six operations, two
    parameters) plus kappa times the pressure error, and its slope in r lies in [0, 1]. The starting resistance costs
    16u. So after n quarters e_r <= (16 + 20 n + 4 n (n + 1)) u. Each failure factor 1 - C_aj r_j adds 8u to e_r, the
    product of M factors in [0, 1] adds 2u per factor, 1 - product 2u: e_F <= M (e_r + 10u) + 2u. The mix over drugs adds
    6u per drug. A path weight is a product of n decimal probabilities, relative error at most 1.01 (2 n) u, and the
    weights sum to exactly 1; the weighted terms are rounded once and summed by math.fsum (correctly rounded) per chunk
    and over chunks: 3u. The mixed value costs as one more failure evaluation from a 16u start, and the final difference
    2u. The total is doubled for second-order terms.
    """
    u = UNIT_ROUNDOFF
    e_r = (16 + 20 * n + 4 * n * (n + 1)) * u
    e_phi = n_mech * (e_r + 10 * u) + 2 * u + 6 * n_drugs * u
    e_mean = e_phi + (2.02 * n + 1) * u + 3 * u
    e_mixed = n_mech * (16 * u + 10 * u) + 2 * u + 6 * n_drugs * u
    return 2.0 * (e_mean + e_mixed + 2 * u)


def step(pi: np.ndarray, r: np.ndarray, x: np.ndarray, kappa: np.ndarray, delta: np.ndarray, lam: float):
    """One quarter of the delay-0 recursion: the drawn row x enters the pressure, then the resistance moves."""
    pi = lam * pi + (1.0 - lam) * x
    return pi, r + kappa * pi * (1.0 - r) - delta * r


def run_history(C, kappa, delta, lam, pi0, r0, draws) -> tuple[np.ndarray, np.ndarray]:
    """Pressure and resistance after the draws, oldest first, from (pi0, r0)."""
    pi, r = np.array(pi0, dtype=np.float64), np.array(r0, dtype=np.float64)
    for a in draws:
        pi, r = step(pi, r, C[a], kappa, delta, lam)
    return pi, r


def enclose(C: np.ndarray, p: np.ndarray, kappa: np.ndarray, delta: np.ndarray, lam: float, n: int) -> dict:
    """Certified enclosure of the exact gap at memory lam from all A^n histories of the n most recent draws."""
    A, M = C.shape
    c = corners(C, p, kappa, delta)
    mixed = float(mean_failure(stationary(c["cbar"], kappa, delta), C, p))
    prefix, suffix, chunks = chunking(A, n)
    sums = [[], [], []]
    for start in range(chunks):
        digits = [(start // A ** (prefix - 1 - k)) % A for k in range(prefix)]
        pi, r = run_history(C, kappa, delta, lam, c["pi0"], c["r0"], digits)
        pi, r = pi[None], r[None]  # (1, 3, M)
        w = np.array([math.prod(p[a] for a in digits)])
        for _ in range(suffix):
            pi = (lam * pi[:, None] + (1.0 - lam) * C[None, :, None, :]).reshape(-1, 3, M)
            r = np.repeat(r, A, axis=0)
            r = r + kappa * pi * (1.0 - r) - delta * r
            w = (w[:, None] * p[None, :]).reshape(-1)
        weighted = w[:, None] * mean_failure(r, C, p)
        for k in range(3):
            sums[k].append(math.fsum(weighted[:, k]))
    g = [math.fsum(s) - mixed for s in sums]
    e = float_error_bound(n, A, M)
    return {"n": n, "G_lo": g[0], "G_hi": g[1], "G_mid": g[2], "float_bound": e, "interval": [g[0] - e, g[1] + e], "mixed_failure": mixed}


def exact_gap_lam0_rational(C, p, kappa, delta) -> Fraction:
    """The exact long-run gap at lam = 0 by Proposition 8.4's closure, in rational arithmetic. Inputs are read through
    their shortest decimal representation, so 0.45 is 9/20, and p must then sum to exactly 1."""
    q = lambda x: Fraction(repr(float(x)))  # noqa: E731
    C = [[q(x) for x in row] for row in np.asarray(C, dtype=np.float64)]
    p = [q(x) for x in np.asarray(p, dtype=np.float64)]
    if sum(p) != 1:
        raise ValueError("p must sum to exactly 1 in its decimal representation; the closure drops the first moments")
    A, M = len(C), len(C[0])
    kappa = [q(x) for x in np.broadcast_to(np.asarray(kappa, dtype=np.float64), (M,))]
    delta = [q(x) for x in np.broadcast_to(np.asarray(delta, dtype=np.float64), (M,))]
    cbar = [sum(p[a] * C[a][j] for a in range(A)) for j in range(M)]
    r_star = [kappa[j] * cbar[j] / (kappa[j] * cbar[j] + delta[j]) for j in range(M)]
    slope = [1 - delta[j] - kappa[j] * cbar[j] for j in range(M)]
    b = [kappa[j] * (1 - r_star[j]) for j in range(M)]
    xi = [[C[a][j] - cbar[j] for j in range(M)] for a in range(A)]
    s = [[1 - C[a][j] * r_star[j] for j in range(M)] for a in range(A)]

    def coeff(T: tuple, U: tuple) -> Fraction:
        total = Fraction(0)
        for a in range(A):
            term = p[a]
            for j in T:
                term *= (slope[j] - kappa[j] * xi[a][j]) if j in U else b[j] * xi[a][j]
            total += term
        return total

    m = {(): Fraction(1)}
    for size in range(1, M + 1):
        for T in itertools.combinations(range(M), size):
            rhs = sum((coeff(T, U) * m[U] for r in range(size) for U in itertools.combinations(T, r)), Fraction(0))
            m[T] = rhs / (1 - coeff(T, T))
    gap = Fraction(0)
    for T, m_T in m.items():
        if len(T) < 2:
            continue
        for a in range(A):
            term = p[a] * m_T
            for j in range(M):
                term *= -C[a][j] if j in T else s[a][j]
            gap -= term
    return gap


# ----------------------------------------------------------------------------------------------------------------------
# Predictions


def point(C, p, kappa, delta, lam: float, n: int, role: str, predicted_sign: int) -> dict:
    G2 = second_order_parts(C, p, kappa, delta, lam)["G2"]
    width = apriori_width(C, p, kappa, delta, lam, n)
    e = float_error_bound(n, *C.shape)
    ratio = abs(G2) / (width + 2.0 * e)
    signed = role in ("low", "high", "h3b")
    return {"role": role, "lam": float(lam), "n": n, "G2": float(G2), "apriori_width": width, "float_bound": e,
            "resolution_ratio": float(ratio) if signed else None, "powered": bool(ratio >= RESOLUTION_TARGET) if signed else None,
            "predicted_sign": predicted_sign}  # fmt: skip


def points_at(inst: dict, delta: float) -> tuple[list[dict], float | None]:
    """The instance's points at one rung of the delta ladder, and G2's root there."""
    C, p, kappa, d = instance_arrays(inst, delta)
    n = depth_for(C.shape[0])
    root = lam_root(C, p, kappa, d)["lam_root"]
    points = []
    if inst["family"] == "two_drug":
        if root is None or 2.0 * root >= 0.99:
            return [], root
        points.append(point(C, p, kappa, d, 0.0, n, "consistency", 0) | {"exact_lam0": float(exact_gap_lam0(C, p, kappa, d))})
        for role, scale in (("low", 0.5), ("root", 1.0), ("high", 2.0)):
            lam = scale * root
            sign = -1 if role == "root" else int(np.sign(second_order_parts(C, p, kappa, d, lam)["G2"]))
            points.append(point(C, p, kappa, d, lam, n, role, sign))
    elif inst["family"] == "broad_drug":
        points.append({"role": "h3", "lam": 0.0, "n": None, "predicted_sign": 1})
        if root is not None and second_order_parts(C, p, kappa, d, 0.0)["G2"] > 0:
            lam = 0.5 * root
            points.append(point(C, p, kappa, d, lam, n, "h3b", int(np.sign(second_order_parts(C, p, kappa, d, lam)["G2"]))))
    else:
        raise ValueError(f"instance {inst['id']}: unknown family {inst['family']!r}")
    return points, root


def predict_instance(inst: dict, spec: dict) -> dict:
    """Choose delta by the ladder rule, then fix the instance's points at it."""
    check_freshness(inst, spec)
    ladder = sorted(spec["delta_ladder"])
    trace, chosen = [], None
    for delta in ladder:
        points, root = points_at(inst, delta)
        signed = [pt for pt in points if pt["role"] in ("low", "high", "h3b")]
        powered = bool(signed) and all(pt["powered"] for pt in signed)
        trace.append({"delta": delta, "lam_root": root, "resolution_ratios": [pt["resolution_ratio"] for pt in signed], "powered": powered})
        if powered and chosen is None:
            chosen = delta
    delta = ladder[-1] if chosen is None else chosen
    points, root = points_at(inst, delta)
    if inst["family"] == "two_drug" and not points:
        raise ValueError(f"instance {inst['id']}: G2 has no root with 2 lam_root < 0.99 at delta {delta}")
    C, p, kappa, d = instance_arrays(inst, delta)
    out = {"id": inst["id"], "family": inst["family"], "C": C.tolist(), "p": p.tolist(), "kappa": kappa.tolist(), "delta": d.tolist(),
           "delta_rule": "ladder" if chosen is not None else "fastest rung, nothing powered", "ladder_trace": trace,
           "support_class": support_class(C, p), "n": depth_for(C.shape[0]), "lam_root": root, "points": points}  # fmt: skip
    if inst["family"] == "two_drug":
        roles = {pt["role"]: pt for pt in points}
        out["bracket"] = bool(roles["low"]["predicted_sign"] > 0 and roles["high"]["predicted_sign"] < 0)
    return out


def predict(cells_path: Path, script_path: Path) -> dict:
    spec = json.loads(cells_path.read_text(encoding="utf-8"))
    ids = [i["id"] for i in spec["instances"]]
    if len(set(ids)) != len(ids):
        raise ValueError("instance ids must be distinct")
    return {"predictions_schema": REPORT_SCHEMA, "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "cells_file": cells_path.resolve().relative_to(ROOT).as_posix(), "cells_sha256": sha256(cells_path),
            "script": script_path.resolve().relative_to(ROOT).as_posix(), "script_sha256": sha256(script_path), "git": git_state(),
            "max_leaves": MAX_LEAVES, "resolution_target": RESOLUTION_TARGET, "h1_min_pass": H1_MIN_PASS,
            "bisect_tolerance": spec["bisect_tolerance"], "bisect_max_steps": spec["bisect_max_steps"],
            "instances": [predict_instance(i, spec) for i in spec["instances"]]}  # fmt: skip


def flat_points(instances: list[dict]) -> list[dict]:
    """Every point with its instance's fields, in a fixed order, for comparison by predictions_match."""
    out = []
    for inst in instances:
        for pt in inst["points"]:
            out.append({"id": inst["id"], "lam_root": inst["lam_root"], "n": inst["n"], "delta": inst["delta"]} | pt)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Certification and scoring


def sign_of_interval(interval: list[float]) -> int:
    lo, hi = interval
    return 1 if lo > 0.0 else (-1 if hi < 0.0 else 0)


def certify_instance(pred: dict, tolerance: float, max_steps: int) -> list[dict]:
    """Every predicted point, then certified bisection between opposite certified signs (module docstring)."""
    C, p, kappa, delta = instance_arrays(pred)
    results = []

    def run(role: str, lam: float, n: int | None) -> dict:
        started = time.time()
        if role == "h3":
            exact = exact_gap_lam0_rational(C, p, kappa, delta)
            row = {"exact_lam0": f"{exact.numerator}/{exact.denominator}", "exact_lam0_float": float(exact), "positive": bool(exact > 0)}
        else:
            row = enclose(C, p, kappa, delta, lam, n)
        results.append({"id": pred["id"], "role": role, "lam": float(lam), "seconds": time.time() - started} | row)
        shown = {k: row[k] for k in ("interval", "exact_lam0") if k in row}
        print(f"  {pred['id']:>3} {role:>11} lam {lam:.6f}  {json.dumps(shown)}", flush=True)
        return results[-1]

    rows = {pt["role"]: run(pt["role"], pt["lam"], pt["n"]) for pt in pred["points"]}
    if pred["family"] != "two_drug":
        return results
    if not (sign_of_interval(rows["low"]["interval"]) > 0 and sign_of_interval(rows["high"]["interval"]) < 0):
        return results
    s_root = sign_of_interval(rows["root"]["interval"])
    if s_root == 0:
        return results
    a, b = (rows["root"]["lam"], rows["high"]["lam"]) if s_root > 0 else (rows["low"]["lam"], rows["root"]["lam"])
    for _ in range(max_steps):
        if b - a <= tolerance * pred["lam_root"]:
            break
        mid = 0.5 * (a + b)
        s = sign_of_interval(run("bisect", mid, pred["n"])["interval"])
        if s == 0:
            break
        a, b = (mid, b) if s > 0 else (a, mid)
    return results


def score(report: dict, predictions: dict) -> dict:
    preds = {i["id"]: i for i in predictions["instances"]}
    rows = {(r["id"], r["role"]): r for r in report["points"] if r["role"] != "bisect"}
    if {(i, pt["role"]) for i, inst in preds.items() for pt in inst["points"]} != set(rows):
        raise ValueError("the report's points are not the predictions' points")
    consistency = []
    for inst_id, inst in preds.items():
        for pt in inst["points"]:
            if pt["role"] == "consistency":
                interval = rows[(inst_id, "consistency")]["interval"]
                consistency.append({"id": inst_id, "interval": interval, "exact_lam0": pt["exact_lam0"],
                                    "contains": interval[0] - 1e-15 <= pt["exact_lam0"] <= interval[1] + 1e-15})  # fmt: skip
    if not all(c["contains"] for c in consistency):
        return {"consistency": "CODE ERROR: an enclosure misses the exact lam = 0 value; nothing else is scored", "consistency_rows": consistency}
    h1, h2, zeros, h3, h3b = [], [], [], None, None
    for inst_id, inst in preds.items():
        pts = {pt["role"]: pt for pt in inst["points"]}
        if inst["family"] == "two_drug":
            low, high = rows[(inst_id, "low")], rows[(inst_id, "high")]
            s_low, s_high = sign_of_interval(low["interval"]), sign_of_interval(high["interval"])
            if not inst["bracket"]:
                status = "no-bracket"
            elif not (pts["low"]["powered"] and pts["high"]["powered"]):
                status = "unpowered"
            else:
                status = "pass" if (s_low > 0 and s_high < 0) else "fail"
            h1.append({"id": inst_id, "delta": inst["delta"][0], "low": low["interval"], "high": high["interval"], "status": status})
            s_root = sign_of_interval(rows[(inst_id, "root")]["interval"])
            h2.append({"id": inst_id, "interval": rows[(inst_id, "root")]["interval"], "status": {-1: "below", 1: "above", 0: "unresolved"}[s_root]})
            signed = sorted([(r["lam"], sign_of_interval(r["interval"])) for r in report["points"] if r["id"] == inst_id and r["role"] != "consistency"])
            positive = [lam for lam, s in signed if s > 0]
            negative = [lam for lam, s in signed if s < 0]
            if status == "pass" and positive and negative:
                a = max(lam for lam in positive if lam < min(negative))
                b = min(lam for lam in negative if lam > a)
                zeros.append({"id": inst_id, "bracket": [a, b], "ratio_to_lam_root": [a / inst["lam_root"], b / inst["lam_root"]]})
        else:
            r = rows[(inst_id, "h3")]
            h3 = {"id": inst_id, "delta": inst["delta"][0], "exact_lam0": r["exact_lam0"], "exact_lam0_float": r["exact_lam0_float"],
                  "status": "pass" if r["positive"] else "fail"}  # fmt: skip
            if "h3b" in pts:
                pt = pts["h3b"]
                s = sign_of_interval(rows[(inst_id, "h3b")]["interval"])
                status = "unpowered" if not pt["powered"] else ("agrees" if s == pt["predicted_sign"] else "disagrees")
                h3b = {"id": inst_id, "lam": pt["lam"], "interval": rows[(inst_id, "h3b")]["interval"], "status": status}
    need = predictions["h1_min_pass"]
    h1_family = "fail" if any(c["status"] == "fail" for c in h1) else ("pass" if sum(c["status"] == "pass" for c in h1) >= need else "inconclusive")
    resolved = [c for c in h2 if c["status"] != "unresolved"]
    if any(c["status"] == "above" for c in h2):
        h2_family = "fail"
    else:
        h2_family = "pass" if len(resolved) >= need else "inconclusive"
    return {"consistency": "pass", "consistency_rows": consistency, "H1": h1_family, "H1_instances": h1, "H2": h2_family,
            "H2_instances": h2, "zeros": zeros, "H3": h3, "H3b": h3b}  # fmt: skip


# ----------------------------------------------------------------------------------------------------------------------
# Command line


def cmd_predict(args: argparse.Namespace) -> int:
    document = predict(args.cells, Path(__file__).resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"claim_s_certify_predictions_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.json"
    write_new(path, document)
    print(f"cells {document['cells_file']}  sha256 {document['cells_sha256']}")
    print(f"script {document['script']}  sha256 {document['script_sha256']}")
    for inst in document["instances"]:
        root = "" if inst["lam_root"] is None else f"{inst['lam_root']:.5f}"
        print(f"{inst['id']} {inst['family']} {inst['support_class']} delta {inst['delta'][0]} ({inst['delta_rule']}) n {inst['n']} lam_root {root}")
        for pt in inst["points"]:
            extra = "" if pt.get("resolution_ratio") is None else f" ratio {pt['resolution_ratio']:.1f} powered {pt['powered']}"
            g2 = "" if "G2" not in pt else f" G2 {pt['G2']:+.3e} width {pt['apriori_width']:.2e}"
            print(f"  {pt['role']:>11} lam {pt['lam']:.5f} predicted {pt['predicted_sign']:+d}{g2}{extra}")
    print(f"\nPredictions: {path.resolve().relative_to(ROOT).as_posix()}  sha256 {sha256(path)}")
    return 0


def cmd_certify(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    cells_path = ROOT / predictions["cells_file"]
    script = Path(__file__).resolve()
    if sha256(cells_path) != predictions["cells_sha256"]:
        parser.error("the cell file differs from the one the predictions were made from")
    if sha256(script) != predictions["script_sha256"]:
        parser.error("this script differs from the one that wrote the predictions; run predict again")
    if not predictions_match(flat_points(predict(cells_path, script)["instances"]), flat_points(predictions["instances"])):
        parser.error("re-deriving the predictions from the cell file gives different values")
    git = git_state()
    if git["dirty"] and not args.allow_dirty:
        parser.error("the code differs from HEAD; certification runs from a committed script and cell file (or pass --allow-dirty, recorded)")
    launch_id = f"claim_s_certify_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    launch_args = launch_arguments(args) | {"tier": "none", "platform": args.platform}
    record_launch(args.out, launch_id, launch_args, git, "local", None, None)
    started = time.time()
    points = [row for inst in predictions["instances"] for row in certify_instance(inst, predictions["bisect_tolerance"], predictions["bisect_max_steps"])]
    report = {"report_schema": REPORT_SCHEMA, "launch_id": launch_id, "tier": "none", "seeds": [], "platform": args.platform,
              "args": launch_args, "git": git, "allow_dirty": bool(args.allow_dirty),
              "predictions_file": args.predictions.resolve().relative_to(ROOT).as_posix(), "predictions_sha256": sha256(args.predictions),
              "cells_sha256": predictions["cells_sha256"], "script_sha256": predictions["script_sha256"], "seconds": time.time() - started,
              "points": points}  # fmt: skip
    path = args.out / f"{launch_id}.json"
    write_new(path, report)
    print(f"\nReport: {path.resolve().relative_to(ROOT).as_posix()}  sha256 {sha256(path)}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    report = json.loads(args.report.read_text(encoding="utf-8"))
    predictions_path = ROOT / report["predictions_file"]
    if sha256(predictions_path) != report["predictions_sha256"]:
        raise SystemExit("the predictions file differs from the one the report was certified from")
    result = score(report, json.loads(predictions_path.read_text(encoding="utf-8")))
    result |= {"report": args.report.resolve().relative_to(ROOT).as_posix(), "report_sha256": sha256(args.report),
               "scorer_sha256": sha256(Path(__file__).resolve())}  # fmt: skip
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"consistency: {result['consistency']}")
    if "H1" in result:
        print(f"H1: {result['H1']}")
        for row in result["H1_instances"]:
            print(f"  {row['id']} delta {row['delta']} {row['status']:>12}  low {row['low']}  high {row['high']}")
        print(f"H2: {result['H2']}")
        for row in result["H2_instances"]:
            print(f"  {row['id']} {row['status']:>10}  at lam_root {row['interval']}")
        for row in result["zeros"]:
            print(f"  zero {row['id']} certified in lam {row['bracket']}, lam / lam_root in {row['ratio_to_lam_root']}")
        if result["H3"] is not None:
            print(f"H3 {result['H3']['id']} delta {result['H3']['delta']}: {result['H3']['status']} (exact gap at lam 0 = {result['H3']['exact_lam0']})")
        if result["H3b"] is not None:
            print(f"H3b {result['H3b']['id']}: {result['H3b']['status']} at lam {result['H3b']['lam']:.5f} {result['H3b']['interval']}")
    print(f"report {result['report_sha256']}, scorer {result['scorer_sha256']}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Feasibility on seen cells of a claim_s_fresh report: each enclosure against the dev Monte Carlo interval. The cells
    are seen, so the output is a check of the code and of the resolution, never evidence."""
    import claim_s_fresh

    report = json.loads(args.report.read_text(encoding="utf-8"))
    fresh_predictions = json.loads((ROOT / report["predictions_file"]).read_text(encoding="utf-8"))
    fresh_predictions["self_sha256"] = sha256(ROOT / report["predictions_file"])
    scored = {r["id"]: r for r in claim_s_fresh.score(report, fresh_predictions)["per_cell"]}
    cells = {c["id"]: c for c in fresh_predictions["cells"]}
    rows = []
    for cell_id in args.cells:
        cell = cells[cell_id]
        C, p, kappa, delta = instance_arrays(cell)
        started = time.time()
        out = enclose(C, p, kappa, delta, cell["lam"], args.depth)
        mc = [float(x) for x in scored[cell_id]["gap_interval"]]
        inside = bool(mc[0] <= out["interval"][0] and out["interval"][1] <= mc[1])
        ratio = abs(cell["G2"]) / (apriori_width(C, p, kappa, delta, cell["lam"], args.depth) + 2.0 * out["float_bound"])
        rows.append({"id": cell_id, "lam": cell["lam"], "depth": args.depth, "enclosure": out, "monte_carlo_interval": mc,
                     "monte_carlo_width": mc[1] - mc[0], "monte_carlo_level": float(scored[cell_id]["level"]), "inside": inside,
                     "resolution_ratio": float(ratio), "seconds": time.time() - started})  # fmt: skip
        print(f"  {cell_id} lam {cell['lam']:.5f}  enclosure {out['interval']}  Monte Carlo {mc}  inside {inside}  ratio {ratio:.1f}")
    document = {"schema": REPORT_SCHEMA, "kind": "feasibility check on seen cells; not evidence", "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "fresh_report": args.report.resolve().relative_to(ROOT).as_posix(), "fresh_report_sha256": sha256(args.report),
                "script_sha256": sha256(Path(__file__).resolve()), "git": git_state(), "rows": rows}  # fmt: skip
    path = args.out / f"claim_s_certify_check_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.json"
    write_new(path, document)
    print(f"\nCheck: {path.resolve().relative_to(ROOT).as_posix()}  sha256 {sha256(path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    pr = sub.add_parser("predict", help="fix delta, depths, points, a priori widths and resolution ratios before any enclosure")
    pr.add_argument("--cells", type=Path, required=True)
    pr.add_argument("--out", type=Path, default=Path("runs/sampling"))
    ce = sub.add_parser("certify", help="enclose the exact gap at every point of a predictions file, then bisect")
    ce.add_argument("--predictions", type=Path, required=True)
    ce.add_argument("--platform", default="local", help="label for the machine the run is on, not a personal name")
    ce.add_argument("--allow-dirty", action="store_true", help="run although the code differs from HEAD; the report records it")
    ce.add_argument("--out", type=Path, default=Path("runs/sampling"))
    sc = sub.add_parser("score", help="apply the rules to a certification report")
    sc.add_argument("report", type=Path)
    sc.add_argument("--json", action="store_true")
    ch = sub.add_parser("check", help="feasibility on seen cells of a claim_s_fresh report; never evidence")
    ch.add_argument("--report", type=Path, required=True)
    ch.add_argument("--cells", nargs="+", required=True)
    ch.add_argument("--depth", type=int, default=22)
    ch.add_argument("--out", type=Path, default=Path("runs/sampling"))
    args = parser.parse_args()
    if args.mode == "predict":
        return cmd_predict(args)
    if args.mode == "certify":
        return cmd_certify(args, parser)
    if args.mode == "check":
        return cmd_check(args)
    return cmd_score(args)


if __name__ == "__main__":
    sys.exit(main())
