"""Claim S reduced diagnostic on fresh cells: predict, simulate and score the exact sampled-minus-mixed gap under
cross-resistant C on the mean-field dynamics.

    python experiments/claim_s_fresh.py predict  --cells experiments/cells/2026-12-05-claim-s-fresh-cells.json
    python experiments/claim_s_fresh.py simulate --predictions runs/sampling/<predictions>.json --tier dev
    python experiments/claim_s_fresh.py score    runs/sampling/<report>.json

The gap of a cell is the long-run conditional failure of a stationary mix p executed as one drug drawn per quarter,
minus the failure of p applied as every quarter's share, from p's stationary state, as in
experiments/sampling_vs_mixing.py:long_run. That file is pinned by a frozen preregistration and is not edited; this
module re-implements the loop so that draws can be keyed by instance (below).

Predict writes, per cell and before any simulation, the quantities each rule scores against (pending/2026-11-30-claim-s-
proof-note.md gives the derivations; the section numbers below are its):

    cbar = C^T p,  Sigma = C^T diag(p) C - cbar cbar^T,  V = (1 - lam)/(1 + lam) Sigma
    r*_j = kappa_j cbar_j / (kappa_j cbar_j + delta_j),  a_j = 1 - delta_j - kappa_j cbar_j,  b_j = kappa_j (1 - r*_j)
    eps_j = kappa_j b_j V_jj lam / ((1 - a_j)(1 - a_j lam))
    S_jk = (1 - a_j a_k lam^2) / ((1 - a_j a_k)(1 - a_j lam)(1 - a_k lam)),  covx_jk = b_j b_k V_jk S_jk
    s_aj = 1 - C_aj r*_j,  g_j = sum_a p_a C_aj prod_{l != j} s_al,  h_jk = sum_a p_a C_aj C_ak prod_{l != j, k} s_al
    J = -sum_j g_j eps_j <= 0,  X = -sum_{j<k} h_jk covx_jk,  G2 = J + X                        (section 9.1)
    lam_root: the first sign change of G2 in lam on (0, 0.99), by bisection, or none
    lam_bound = 1 / (2 + min_j a_j) over mechanisms with V_jj > 0 and cbar_j > 0: lam >= lam_bound gives G2 <= 0
                                                                                              (Proposition 9.4)
    exact gap at lam = 0, any M: the moment closure of Proposition 8.4 over subsets T of mechanisms,
        m_T (1 - c(T, T)) = sum_{U strictly inside T} c(T, U) m_U,  m_{} = 1,
        c(T, U) = sum_a p_a prod_{j in U} (a_j - kappa_j xi_aj) prod_{j in T \\ U} b_j xi_aj,  xi_aj = C_aj - cbar_j,
        G = -sum_a p_a sum_{|T| >= 2} prod_{j not in T} s_aj prod_{j in T} (-C_aj) m_T
    For M = 2 this is Theorem 8.2 (ii): G = -h_12 b_1 b_2 Sigma_12 / (1 - a_1 a_2 - kappa_1 kappa_2 Sigma_12).
    power, from the linearised dynamics (A1 of section 9.1): the conditional failure is sum_j g_j e_j to first order,
    e_j a linear filter of eta_j with gain b_j / (1 - a_j) at zero frequency, and eta has long-run variance Sigma, so
        sd of one seed's window mean ~ sqrt(sum_jk g_j g_k b_j b_k Sigma_jk / ((1 - a_j)(1 - a_k)) / window),
    whatever lam. The predicted Bonferroni half-width over the seeds follows, and power_ratio = |G2| / half-width.
    Window rule: WINDOW_SHORT when power_ratio at WINDOW_SHORT is at least POWER_TARGET, else WINDOW_LONG; every D cell
    takes WINDOW_LONG. The cell file stores the window; predict refuses a cell whose window breaks the rule.

Families and the rule stored with each cell:
  A  per-drug comonotone C (Theorem 6.2): predicted sign -1, strict at lam in (0, 1); at lam = 0 the exact value.
     Refuted by an interval entirely above 0.
  C  sign(G2) and the root in lam (section 9): bracket cells at 0.5 and 2 times lam_root; mild cells (every
     kappa_j <= MILD_KAPPA) predicted accurate, |mean gap - G2| / (|J| + |X|) inside the band; stress cells reported.
  D  the bound (Proposition 9.4, a G2 statement): cells above lam_bound predicted G2 <= 0; the run reports whether
     the exact gap's sign agrees. Cells below the bound carry sign(G2).
S-X2 (M = 2, lam = 0, oppositely monotone columns) is exact and gets no cell.

Draws are keyed by instance: every cell of one (C, p) instance uses the same drug sequence per seed, from
SeedSequence(seed, spawn_key=(2, instance_index)), so bracket cells and the eps sweep are paired through common random
numbers, while different instances draw independently. The spawn key differs from ocmdp.eval.seeds.policy_rng's (1,),
so no stream of the frozen Claim S run is reused.

Statistics: per cell, the mean over the tier's seeds of the per-seed conditional gap and its two-sided Student-t
interval at level 1 - 0.05 / n_F, n_F the number of cells of the cell's family (Bonferroni within a family). A sign
cell agrees when its interval excludes 0 on the predicted side, disagrees when it excludes 0 on the other side, and is
unresolved otherwise. The verdicts and refutation clauses are in score(); an unresolved cell is never read as support.

Simulate runs on dev seeds only, refuses a predictions file whose cell-file or script hash differs from what it reads
now, re-derives every prediction and refuses on any difference, and refuses a tree whose code differs from HEAD
unless --allow-dirty is given (recorded in the report). It writes the report and a launch record under --out.
"""

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import t_interval, t_quantile  # noqa: E402
from train_agent import ROOT, check_seed_file, git_state, launch_arguments, load_tiers, record_launch  # noqa: E402

REPORT_SCHEMA = 1
FAMILIES = ("A", "C", "D")
CELL_BAND = 0.15  # the frozen Claim S cell guard's band, reused for the accuracy rule
MILD_KAPPA = 0.10  # a cell is mild when every kappa_j <= this; only mild cells carry an accuracy prediction
FAMILY_ALPHA = 0.05  # split by Bonferroni over the cells of a family
RESOLVED_SHARE = 0.75  # V3 passes only when at least this share of its sign cells resolves
LAM_ROOT_TOLERANCE = 5e-5  # a bracket cell's lam may differ from its rule's value by rounding only
ROOT_SCALE = {"low": 0.5, "high": 2.0}
CHUNK = 5000  # quarters simulated per call, to bound memory; the arithmetic is the same as one call
WINDOW_SHORT, WINDOW_LONG = 40000, 200000  # quarters averaged per seed
POWER_TARGET = 3.0  # |G2| in predicted Bonferroni half-widths at WINDOW_SHORT, below which a cell takes WINDOW_LONG
SEEDS_FOR_POWER = 100  # the dev tier's size, used only to predict half-widths


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------------------------------
# Closed forms


def instance_arrays(cell: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """C (A, M), p (A,), kappa (M,), delta (M,) of a cell, with scalar rates broadcast."""
    C = np.asarray(cell["C"], dtype=np.float64)
    p = np.asarray(cell["p"], dtype=np.float64)
    M = C.shape[1]
    kappa = np.broadcast_to(np.asarray(cell["kappa"], dtype=np.float64), (M,)).copy()
    delta = np.broadcast_to(np.asarray(cell["delta"], dtype=np.float64), (M,)).copy()
    return C, p, kappa, delta


def check_instance(C: np.ndarray, p: np.ndarray, kappa: np.ndarray, delta: np.ndarray) -> None:
    """The premises P1-P3 of the proof note: C in [0, 1] with nonzero rows, p an interior distribution, delta > 0 and
    kappa + delta <= 1."""
    if C.ndim != 2 or (C < 0).any() or (C > 1).any() or (C.sum(1) == 0).any():
        raise ValueError("C must be a matrix in [0, 1] with every row nonzero")
    if p.shape != (C.shape[0],) or (p <= 0).any() or not np.isclose(p.sum(), 1.0):
        raise ValueError("p must be an interior distribution over the rows of C")
    if (delta <= 0).any() or (kappa < 0).any() or (kappa + delta > 1).any():
        raise ValueError("need kappa >= 0, delta > 0 and kappa + delta <= 1 per mechanism")


def moments(C: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean cbar and covariance Sigma of a drawn drug's row of C under p."""
    cbar = C.T @ p
    return cbar, C.T @ (p[:, None] * C) - np.outer(cbar, cbar)


def second_order_parts(C: np.ndarray, p: np.ndarray, kappa: np.ndarray, delta: np.ndarray, lam: float) -> dict:
    """J, X and G2 = J + X of section 9.1, with the intermediate quantities."""
    cbar, Sigma = moments(C, p)
    V = (1.0 - lam) / (1.0 + lam) * Sigma
    r_star = kappa * cbar / (kappa * cbar + delta)
    a = 1.0 - delta - kappa * cbar
    b = kappa * (1.0 - r_star)
    eps = kappa * b * np.diag(V) * lam / ((1.0 - a) * (1.0 - a * lam))
    aa = np.outer(a, a)
    S = (1.0 - aa * lam**2) / ((1.0 - aa) * np.outer(1.0 - a * lam, 1.0 - a * lam))
    covx = np.outer(b, b) * V * S
    s = 1.0 - C * r_star  # (A, M)
    M = C.shape[1]
    g = np.zeros(M)
    h = np.zeros((M, M))
    for j in range(M):
        others = [l for l in range(M) if l != j]
        g[j] = (p * C[:, j] * s[:, others].prod(1)).sum()
        for k in range(j + 1, M):
            rest = [l for l in range(M) if l not in (j, k)]
            h[j, k] = h[k, j] = (p * C[:, j] * C[:, k] * s[:, rest].prod(1)).sum()
    J = -float((g * eps).sum())
    X = -float(sum(h[j, k] * covx[j, k] for j in range(M) for k in range(j + 1, M)))
    return {"J": J, "X": X, "G2": J + X, "cbar": cbar, "Sigma": Sigma, "r_star": r_star, "a": a, "b": b, "eps": eps, "covx": covx,
            "g": g, "h": h}  # fmt: skip


def lam_bound(C: np.ndarray, p: np.ndarray, kappa: np.ndarray, delta: np.ndarray) -> float:
    """1 / (2 + min_j a_j) over mechanisms with V_jj > 0 that some drawable drug selects: above it, G2 <= 0."""
    cbar, Sigma = moments(C, p)
    a = 1.0 - delta - kappa * cbar
    live = (np.diag(Sigma) > 1e-15) & (cbar > 0)
    if not live.any():
        raise ValueError("no mechanism varies under p, so G2 is identically 0 and the bound is void")
    return float(1.0 / (2.0 + a[live].min()))


def lam_root(C: np.ndarray, p: np.ndarray, kappa: np.ndarray, delta: np.ndarray, hi: float = 0.99, grid: int = 400) -> dict:
    """The first sign change of G2 in lam on (0, hi), bisected to 1e-12, and how many sign changes the grid sees."""
    lams = np.linspace(0.0, hi, grid + 1)
    values = np.array([second_order_parts(C, p, kappa, delta, lam)["G2"] for lam in lams])
    signs = np.sign(values)
    changes = [i for i in range(grid) if signs[i] != 0 and signs[i + 1] != 0 and signs[i] != signs[i + 1]]
    if not changes:
        return {"lam_root": None, "sign_changes": 0, "G2_at_zero": float(values[0])}
    lo, up = lams[changes[0]], lams[changes[0] + 1]
    f_lo = values[changes[0]]
    for _ in range(100):
        mid = 0.5 * (lo + up)
        f_mid = second_order_parts(C, p, kappa, delta, mid)["G2"]
        if np.sign(f_mid) == np.sign(f_lo):
            lo, f_lo = mid, f_mid
        else:
            up = mid
    return {"lam_root": float(0.5 * (lo + up)), "sign_changes": len(changes), "G2_at_zero": float(values[0])}


def exact_gap_lam0(C: np.ndarray, p: np.ndarray, kappa: np.ndarray, delta: np.ndarray) -> float:
    """The exact long-run gap at lam = 0 by Proposition 8.4's moment closure, for any M and any delay."""
    cbar, _ = moments(C, p)
    r_star = kappa * cbar / (kappa * cbar + delta)
    a = 1.0 - delta - kappa * cbar
    b = kappa * (1.0 - r_star)
    xi = C - cbar  # (A, M)
    s = 1.0 - C * r_star
    M = C.shape[1]

    def c(T: tuple, U: tuple) -> float:
        slope = np.prod([a[j] - kappa[j] * xi[:, j] for j in U], axis=0) if U else np.ones(len(p))
        drive = np.prod([b[j] * xi[:, j] for j in T if j not in U], axis=0) if len(U) < len(T) else np.ones(len(p))
        return float((p * slope * drive).sum())

    m = {(): 1.0}
    for size in range(1, M + 1):
        for T in itertools.combinations(range(M), size):
            rhs = sum(c(T, U) * m[U] for r in range(size) for U in itertools.combinations(T, r))
            m[T] = rhs / (1.0 - c(T, T))
    gap = 0.0
    for T, m_T in m.items():
        if len(T) < 2:
            continue
        outside = [j for j in range(M) if j not in T]
        gap -= float((p * s[:, outside].prod(1) * np.prod([-C[:, j] for j in T], axis=0) * m_T).sum())
    return gap


def linear_noise_sd(C: np.ndarray, p: np.ndarray, kappa: np.ndarray, delta: np.ndarray, window: int) -> float:
    """Standard deviation of one seed's window mean of the conditional failure, to first order in the fluctuations."""
    parts = second_order_parts(C, p, kappa, delta, 0.0)
    gain = parts["g"] * parts["b"] / (1.0 - parts["a"])
    return float(np.sqrt(max(gain @ parts["Sigma"] @ gain, 0.0) / window))


def predicted_half_width(C: np.ndarray, p: np.ndarray, kappa: np.ndarray, delta: np.ndarray, window: int, family_size: int) -> float:
    """Half-width of the family-level Bonferroni interval of the mean over SEEDS_FOR_POWER seeds, from linear_noise_sd."""
    level = 1.0 - FAMILY_ALPHA / family_size
    return t_quantile(0.5 + level / 2, SEEDS_FOR_POWER - 1) * linear_noise_sd(C, p, kappa, delta, window) / np.sqrt(SEEDS_FOR_POWER)


def window_rule(C: np.ndarray, p: np.ndarray, kappa: np.ndarray, delta: np.ndarray, G2: float, family: str, family_size: int) -> int:
    if family == "D":
        return WINDOW_LONG
    half = predicted_half_width(C, p, kappa, delta, WINDOW_SHORT, family_size)
    return WINDOW_SHORT if abs(G2) >= POWER_TARGET * half else WINDOW_LONG


def _comonotone(x: np.ndarray, y: np.ndarray) -> bool:
    """No pair of drugs ordered one way by x and the other way by y."""
    dx, dy = x[:, None] - x[None, :], y[:, None] - y[None, :]
    return not ((dx > 1e-12) & (dy < -1e-12)).any()


def support_class(C: np.ndarray, p: np.ndarray) -> str:
    """Which exact statement, if any, covers the instance: single-support rows (one-hot included), per-drug comonotone
    columns (Theorem 6.2), oppositely monotone columns at M = 2 (Theorem 8.2 iii), or general."""
    drawable = p > 0
    rows = C[drawable]
    if (np.count_nonzero(rows, axis=1) <= 1).all():
        return "single-support"
    per_drug = all(_comonotone(rows[:, j], rows[:, k]) for row in rows for j, k in itertools.combinations(np.flatnonzero(row), 2))
    if per_drug:
        return "comonotone"
    if C.shape[1] == 2 and _comonotone(rows[:, 0], -rows[:, 1]):
        return "opposite-M2"
    return "general"


# ----------------------------------------------------------------------------------------------------------------------
# Cells and predictions


def load_cells(path: Path) -> dict:
    spec = json.loads(path.read_text(encoding="utf-8"))
    cells = spec["cells"]
    if not cells:
        raise ValueError(f"{path} holds no cells")
    ids = [c["id"] for c in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("cell ids must be distinct")
    for c in cells:
        if c["family"] not in FAMILIES:
            raise ValueError(f"cell {c['id']}: family must be one of {FAMILIES}")
        C, p, kappa, delta = instance_arrays(c)
        check_instance(C, p, kappa, delta)
        if not 0.0 <= c["lam"] < 1.0 or c["delay"] < 0 or c["window"] < 1:
            raise ValueError(f"cell {c['id']}: need lam in [0, 1), delay >= 0 and window >= 1")
    return spec


def instances(cells: list[dict]) -> list[tuple]:
    """Distinct (C, p) pairs in order of first appearance; a cell's instance index keys its draws."""
    seen = []
    for c in cells:
        key = (tuple(map(tuple, c["C"])), tuple(c["p"]))
        if key not in seen:
            seen.append(key)
    return seen


def instance_index(cell: dict, keys: list[tuple]) -> int:
    return keys.index((tuple(map(tuple, cell["C"])), tuple(cell["p"])))


def predict_cell(cell: dict, keys: list[tuple], family_size: int) -> dict:
    C, p, kappa, delta = instance_arrays(cell)
    lam = float(cell["lam"])
    parts = second_order_parts(C, p, kappa, delta, lam)
    root = lam_root(C, p, kappa, delta)
    bound = lam_bound(C, p, kappa, delta)
    mild = bool((kappa <= MILD_KAPPA).all())
    cls = support_class(C, p)
    scale = abs(parts["J"]) + abs(parts["X"])
    out = {"id": cell["id"], "family": cell["family"], "instance": instance_index(cell, keys), "label": cell.get("label", ""),
           "C": C.tolist(), "p": p.tolist(), "kappa": kappa.tolist(), "delta": delta.tolist(), "lam": lam, "delay": int(cell["delay"]),
           "window": int(cell["window"]), "support_class": cls, "mild": mild, "J": parts["J"], "X": parts["X"], "G2": parts["G2"],
           "sign_G2": int(np.sign(parts["G2"])) if scale > 0 else 0, "scale": scale, "Sigma": parts["Sigma"].tolist(),
           "a": parts["a"].tolist(), "lam_root": root["lam_root"], "G2_sign_changes": root["sign_changes"], "lam_bound": bound,
           "exact_lam0": exact_gap_lam0(C, p, kappa, delta) if lam == 0.0 else None}  # fmt: skip
    half = predicted_half_width(C, p, kappa, delta, out["window"], family_size)
    if half == 0.0:
        raise ValueError(f"cell {cell['id']}: the first-order gains cancel on this instance, so the linear noise vanishes and the "
                         "window rule has nothing to work from; use an instance with unequal masses or rates")  # fmt: skip
    reference = out["exact_lam0"] if lam == 0.0 else parts["G2"]
    out |= {"predicted_seed_sd": linear_noise_sd(C, p, kappa, delta, out["window"]), "predicted_half_width": half, "power_ratio": abs(reference) / half}
    expected_window = window_rule(C, p, kappa, delta, reference, cell["family"], family_size)
    if out["window"] != expected_window:
        raise ValueError(f"cell {cell['id']}: window {out['window']} breaks the window rule, which gives {expected_window}")
    rule = cell.get("lam_rule")
    if rule in ROOT_SCALE:
        if root["lam_root"] is None:
            raise ValueError(f"cell {cell['id']}: lam_rule {rule} but G2 has no root in lam")
        expected = ROOT_SCALE[rule] * root["lam_root"]
        if abs(lam - expected) > LAM_ROOT_TOLERANCE:
            raise ValueError(f"cell {cell['id']}: lam {lam} is not {ROOT_SCALE[rule]} x lam_root = {expected:.6f}")
    elif rule in ("above_bound", "below_bound"):
        if (lam > bound) != (rule == "above_bound"):
            raise ValueError(f"cell {cell['id']}: lam {lam} is not {rule.replace('_', ' the ')} {bound:.6f}")
    elif rule is not None:
        raise ValueError(f"cell {cell['id']}: unknown lam_rule {rule!r}")
    out["lam_rule"] = rule
    out["rule"] = scoring_rule(out)
    return out


def scoring_rule(pred: dict) -> dict:
    """What the scorer will read for this cell, fixed with the prediction."""
    family = pred["family"]
    if family == "A":
        if pred["support_class"] not in ("comonotone", "single-support"):
            raise ValueError(f"cell {pred['id']}: family A needs per-drug comonotone columns, got {pred['support_class']}")
        strict = pred["lam"] > 0.0 or (pred["exact_lam0"] is not None and pred["exact_lam0"] < 0.0)
        exact_band = CELL_BAND if pred["lam"] == 0.0 and pred["exact_lam0"] != 0.0 else None
        return {"verdict": "V1", "predicted_sign": -1 if strict else 0, "exact": pred["exact_lam0"], "accuracy_band": exact_band}
    if family == "C":
        return {"verdict": "V3", "predicted_sign": pred["sign_G2"], "bracket": pred["lam_rule"] if pred["lam_rule"] in ROOT_SCALE else None,
                "accuracy_band": CELL_BAND if pred["mild"] and pred["scale"] > 0 else None}  # fmt: skip
    above = pred["lam_rule"] == "above_bound"
    return {"verdict": "V5" if above else "V3", "predicted_sign": -1 if above else pred["sign_G2"], "above_bound": above,
            "accuracy_band": CELL_BAND if pred["mild"] and pred["scale"] > 0 else None}  # fmt: skip


def predict(cells_path: Path, script_path: Path) -> dict:
    spec = load_cells(cells_path)
    keys = instances(spec["cells"])
    counts = {f: sum(c["family"] == f for c in spec["cells"]) for f in FAMILIES}
    preds = [predict_cell(c, keys, counts[c["family"]]) for c in spec["cells"]]
    return {"predictions_schema": REPORT_SCHEMA, "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "cells_file": cells_path.resolve().relative_to(ROOT).as_posix(), "cells_sha256": sha256(cells_path),
            "script": script_path.resolve().relative_to(ROOT).as_posix(), "script_sha256": sha256(script_path), "git": git_state(),
            "family_counts": counts, "family_levels": {f: 1.0 - FAMILY_ALPHA / n for f, n in counts.items() if n},
            "cell_band": CELL_BAND, "mild_kappa": MILD_KAPPA, "windows": [WINDOW_SHORT, WINDOW_LONG], "power_target": POWER_TARGET,
            "seeds_for_power": SEEDS_FOR_POWER, "instances": len(keys), "cells": preds}  # fmt: skip


def predictions_match(a: list[dict], b: list[dict]) -> bool:
    """Two prediction lists agree when every numeric field agrees to rounding and every other field exactly."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x.keys() != y.keys():
            return False
        for key in x:
            if isinstance(x[key], (int, float)) and not isinstance(x[key], bool) and x[key] is not None and y[key] is not None:
                if not np.isclose(x[key], y[key], rtol=1e-9, atol=1e-15):
                    return False
            elif isinstance(x[key], list):
                if not np.allclose(np.asarray(x[key], dtype=float), np.asarray(y[key], dtype=float), rtol=1e-9, atol=1e-15):
                    return False
            elif x[key] != y[key]:
                return False
    return True


# ----------------------------------------------------------------------------------------------------------------------
# Simulation


def draws(seed: int, instance: int, total: int, p: np.ndarray) -> np.ndarray:
    """Drug indices for one seed of one instance: uniforms from a stream keyed by (seed, instance), inverted through p."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2, instance)))
    u = rng.random(total)
    return np.minimum(np.searchsorted(np.cumsum(p), u, side="right"), len(p) - 1)


def model_for(pred: dict):
    from ocmdp.envs.toy import ToyConfig
    from ocmdp.theory.mean_field import MeanFieldModel

    config = ToyConfig(cross_resistance=tuple(tuple(row) for row in pred["C"]), kappa=tuple(pred["kappa"]), delta=tuple(pred["delta"]),
                       lam=pred["lam"], delay=pred["delay"])  # fmt: skip
    return MeanFieldModel(config)


def long_run(model, p: np.ndarray, drawn: np.ndarray, burn_in: int, window: int) -> dict:
    """Per-seed conditional and raw sampled-minus-mixed long-run failure, from p's stationary state.

    drawn (R, >= burn_in + window) holds each replicate's drug sequence. The conditional estimator is
    sum_a p_a F_a(r_t) at the quarter's opening resistance; the raw one is the drawn drug's failure. The schedule is
    simulated in chunks carrying the state forward, which is arithmetically the same as one call.
    """
    from ocmdp.core.selection import failure_probability, stationary_resistance
    from ocmdp.theory.mean_field import MeanFieldState

    pt = torch.from_numpy(p)
    r_star = torch.from_numpy(stationary_resistance(p @ model.C.numpy(), model.kappa.numpy(), model.delta.numpy()))
    total = burn_in + window
    n_drugs = len(p)
    states = {"sampled": MeanFieldState(r_star, pt.clone(), tuple(pt.clone() for _ in range(model.config.delay))),
              "mixed": MeanFieldState(r_star, pt.clone(), tuple(pt.clone() for _ in range(model.config.delay)))}  # fmt: skip
    cond_s = torch.zeros(drawn.shape[0], dtype=torch.float64)
    raw_s = torch.zeros(drawn.shape[0], dtype=torch.float64)
    cond_m = torch.zeros(1, dtype=torch.float64)
    for start in range(0, total, CHUNK):
        stop = min(start + CHUNK, total)
        sampled = torch.nn.functional.one_hot(torch.from_numpy(drawn[:, start:stop]), n_drugs).to(torch.float64)
        mixed = pt.expand(1, stop - start, -1)
        fail_s, rs_s, states["sampled"] = model.simulate(sampled, states["sampled"])
        fail_m, rs_m, states["mixed"] = model.simulate(mixed, states["mixed"])
        keep = slice(max(burn_in - start, 0), stop - start)
        cond_s += (pt * failure_probability(rs_s[:, :-1, :], model.C)).sum(-1)[:, keep].sum(-1)
        raw_s += fail_s[:, keep].sum(-1)
        cond_m += (pt * failure_probability(rs_m[:, :-1, :], model.C)).sum(-1)[:, keep].sum(-1)
    cond_s, raw_s, cond_m = cond_s / window, raw_s / window, cond_m / window
    return {"conditional": (cond_s - cond_m).numpy(), "raw": (raw_s - cond_m).numpy(), "mixed_failure": float(cond_m[0])}


def simulate_cells(preds: list[dict], seeds: list[int], burn_in: int) -> list[dict]:
    """Every cell, with draws shared within an instance: one sequence per (seed, instance), cut to each cell's window."""
    longest = {}
    for pred in preds:
        longest[pred["instance"]] = max(longest.get(pred["instance"], 0), burn_in + pred["window"])
    sequences = {}
    results = []
    for pred in preds:
        key = pred["instance"]
        if key not in sequences:
            p = np.asarray(pred["p"])
            sequences[key] = np.stack([draws(s, key, longest[key], p) for s in seeds])
        started = time.time()
        out = long_run(model_for(pred), np.asarray(pred["p"]), sequences[key], burn_in, pred["window"])
        results.append({"id": pred["id"], "family": pred["family"], "instance": key, "lam": pred["lam"], "delay": pred["delay"],
                        "window": pred["window"], "mixed_failure": out["mixed_failure"], "gap_conditional_values": out["conditional"].tolist(),
                        "gap_raw_values": out["raw"].tolist(), "seconds": time.time() - started})  # fmt: skip
        print(f"  {pred['id']:>10} lam {pred['lam']:.4f}  gap {out['conditional'].mean():+.3e}  ({results[-1]['seconds']:.0f}s)", flush=True)
    return results


# ----------------------------------------------------------------------------------------------------------------------
# Scoring


def sign_status(lo: float, hi: float, predicted: int) -> str:
    if predicted == 0:
        return "no-prediction"
    if (predicted < 0 and hi < 0.0) or (predicted > 0 and lo > 0.0):
        return "agrees"
    if (predicted < 0 and lo > 0.0) or (predicted > 0 and hi < 0.0):
        return "disagrees"
    return "unresolved"


def band_status(lo: float, hi: float, band: float) -> str:
    if -band <= lo and hi <= band:
        return "accurate"
    if hi < -band or lo > band:
        return "inaccurate"
    return "unresolved"


def score(report: dict, predictions: dict) -> dict:
    """Per-cell sign and accuracy statuses at the family's Bonferroni level, then the verdicts and refutation clauses."""
    if report["predictions_sha256"] != predictions.get("self_sha256", report["predictions_sha256"]):
        raise ValueError("the report was simulated from a different predictions file")
    preds = {p["id"]: p for p in predictions["cells"]}
    cells = report["cells"]
    if {c["id"] for c in cells} != set(preds):
        raise ValueError("the report's cells are not the predictions' cells")
    n = len(report["seeds"])
    counts = predictions["family_counts"]
    per_cell = []
    for c in cells:
        pred = preds[c["id"]]
        rule = pred["rule"]
        g = np.asarray(c["gap_conditional_values"], dtype=float)
        if g.shape != (n,) or not np.isfinite(g).all():
            raise ValueError(f"cell {c['id']}: need one finite gap per seed")
        level = 1.0 - FAMILY_ALPHA / counts[pred["family"]]
        ci = t_interval(g, level)
        lo, hi = ci["mean"] - ci["half_width"], ci["mean"] + ci["half_width"]
        row = {"id": c["id"], "family": pred["family"], "instance": pred["instance"], "label": pred["label"], "lam": pred["lam"],
               "lam_rule": pred["lam_rule"], "kappa": pred["kappa"], "delay": pred["delay"], "mild": pred["mild"], "level": level,
               "gap_mean": ci["mean"], "gap_interval": [lo, hi],
               "G2": pred["G2"], "exact_lam0": pred["exact_lam0"], "predicted_sign": rule["predicted_sign"],
               "sign": sign_status(lo, hi, rule["predicted_sign"]), "accuracy": None, "error_interval": None}  # fmt: skip
        if rule.get("accuracy_band") is not None:
            reference = pred["exact_lam0"] if pred["lam"] == 0.0 else pred["G2"]
            denominator = abs(reference) if pred["lam"] == 0.0 else pred["scale"]
            e = t_interval((g - reference) / denominator, level)
            e_lo, e_hi = e["mean"] - e["half_width"], e["mean"] + e["half_width"]
            row |= {"error_mean": e["mean"], "error_interval": [e_lo, e_hi], "accuracy": band_status(e_lo, e_hi, rule["accuracy_band"])}
        per_cell.append(row)

    a_cells = [r for r in per_cell if r["family"] == "A"]
    c_cells = [r for r in per_cell if r["family"] == "C"]
    d_above = [r for r in per_cell if r["family"] == "D" and preds[r["id"]]["rule"]["above_bound"]]
    d_below = [r for r in per_cell if r["family"] == "D" and not preds[r["id"]]["rule"]["above_bound"]]
    sign_cells = [r for r in c_cells + d_below if r["predicted_sign"] != 0]

    def v1() -> str:
        if any(r["sign"] == "disagrees" for r in a_cells):
            return "refuted"
        strict = [r for r in a_cells if r["predicted_sign"] != 0]
        return "supported" if strict and all(r["sign"] == "agrees" for r in strict) else "unresolved"

    def v3() -> str:
        if any(r["sign"] == "disagrees" for r in sign_cells):
            return "fail"
        resolved = sum(r["sign"] == "agrees" for r in sign_cells)
        return "pass" if sign_cells and resolved >= RESOLVED_SHARE * len(sign_cells) else "inconclusive"

    def brackets() -> list[dict]:
        """Bracket pairs share an instance, rates and delay; a low cell without a high partner (the delay-2 cell) is a sign
        cell only."""
        out = []
        groups = sorted({(r["instance"], tuple(r["kappa"]), r["delay"]) for r in c_cells if r["lam_rule"] in ROOT_SCALE})
        for key in groups:
            pair = {r["lam_rule"]: r for r in c_cells if (r["instance"], tuple(r["kappa"]), r["delay"]) == key and r["lam_rule"] in ROOT_SCALE}
            if set(pair) != set(ROOT_SCALE):
                continue
            low, high = pair["low"], pair["high"]
            resolved = low["sign"] in ("agrees", "disagrees") and high["sign"] in ("agrees", "disagrees")
            same = resolved and (low["gap_interval"][0] > 0) == (high["gap_interval"][0] > 0)
            status = "root-missed" if same else ("located" if low["sign"] == "agrees" and high["sign"] == "agrees" else "unresolved")
            out.append({"instance": key[0], "low": low["id"], "high": high["id"], "status": status})
        return out

    def v4() -> str:
        mild = [r for r in per_cell if r["accuracy"] is not None and r["lam"] > 0.0 and r["mild"]]
        if any(r["accuracy"] == "inaccurate" for r in mild):
            return "fail"
        return "pass" if mild and all(r["accuracy"] == "accurate" for r in mild) else "inconclusive"

    def v4_exact() -> str:
        exact = [r for r in per_cell if r["accuracy"] is not None and r["lam"] == 0.0]
        if any(r["accuracy"] == "inaccurate" for r in exact):
            return "fail"
        return "pass" if exact and all(r["accuracy"] == "accurate" for r in exact) else ("inconclusive" if exact else "no-cells")

    def v5() -> str:
        if any(r["sign"] == "disagrees" for r in d_above):
            return "refuted-for-exact-gap"
        return "consistent" if d_above and all(r["sign"] == "agrees" for r in d_above) else "untested"

    bracket_rows = brackets()
    predicted_positive = [r for r in sign_cells if r["predicted_sign"] > 0]
    verdicts = {"V1_comonotone_sign": v1(), "V3_second_order_sign": v3(), "V4_mild_accuracy": v4(), "V4_exact_lam0_accuracy": v4_exact(),
                "V5_bound_for_exact_gap": v5(), "root_brackets": bracket_rows}  # fmt: skip
    refutations = {"R1_comonotone_sign_refuted": verdicts["V1_comonotone_sign"] == "refuted",
                   "R3_second_order_sign_disagrees": verdicts["V3_second_order_sign"] == "fail",
                   "R4_root_missed": any(b["status"] == "root-missed" for b in bracket_rows),
                   "R5_bound_fails_for_exact_gap": verdicts["V5_bound_for_exact_gap"] == "refuted-for-exact-gap",
                   "R6_no_predicted_harm_observed": bool(predicted_positive) and not any(r["sign"] == "agrees" for r in predicted_positive)}  # fmt: skip
    stress = [r for r in per_cell if not r["mild"] and r["lam"] > 0.0]
    return {"verdicts": verdicts, "refutations": refutations, "seeds": n, "family_levels": predictions["family_levels"],
            "cells": len(per_cell), "sign_cells": len(sign_cells), "resolved_sign_cells": sum(r["sign"] == "agrees" for r in sign_cells),
            "predicted_positive_cells": [r["id"] for r in predicted_positive],
            "predicted_positive_agreeing": [r["id"] for r in predicted_positive if r["sign"] == "agrees"],
            "stress_cells": [{"id": r["id"], "gap_interval": r["gap_interval"], "G2": r["G2"], "sign": r["sign"]} for r in stress],
            "per_cell": per_cell}  # fmt: skip


# ----------------------------------------------------------------------------------------------------------------------
# Command line


def cmd_predict(args: argparse.Namespace) -> int:
    script = Path(__file__).resolve()
    document = predict(args.cells, script)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"claim_s_fresh_predictions_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.json"
    with path.open("x", encoding="utf-8", newline="\n") as fh:  # noclobber: nothing under runs/ is rewritten
        json.dump(document, fh, indent=2)
    print(f"cells {document['cells_file']}  sha256 {document['cells_sha256']}")
    print(f"script {document['script']}  sha256 {document['script_sha256']}")
    print(f"{len(document['cells'])} cells in {document['instances']} instances; family counts {document['family_counts']}")
    print(f"  {'id':>10} {'fam':>3} {'class':>14} {'lam':>7} {'rule':>11} {'G2':>11} {'J':>11} {'X':>11} {'root':>8} {'bound':>7} {'exact lam0':>11} "
          f"{'window':>7} {'power':>6}")  # fmt: skip
    for c in document["cells"]:
        root = "" if c["lam_root"] is None else f"{c['lam_root']:.4f}"
        exact = "" if c["exact_lam0"] is None else f"{c['exact_lam0']:+.3e}"
        print(f"  {c['id']:>10} {c['family']:>3} {c['support_class']:>14} {c['lam']:>7.4f} {str(c['lam_rule'] or ''):>11} {c['G2']:>+11.3e} "
              f"{c['J']:>+11.3e} {c['X']:>+11.3e} {root:>8} {c['lam_bound']:>7.4f} {exact:>11} {c['window']:>7} {c['power_ratio']:>6.1f}")  # fmt: skip
    print(f"\nPredictions: {path.resolve().relative_to(ROOT).as_posix()}  sha256 {sha256(path)}")
    return 0


def cmd_simulate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.tier != "dev":
        parser.error("this diagnostic runs on dev seeds only; a test-tier check needs a new dated preregistration")
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    predictions_sha256 = sha256(args.predictions)
    cells_path = ROOT / predictions["cells_file"]
    script = Path(__file__).resolve()
    if sha256(cells_path) != predictions["cells_sha256"]:
        parser.error(f"{cells_path.relative_to(ROOT).as_posix()} differs from the file the predictions were made from")
    if sha256(script) != predictions["script_sha256"]:
        parser.error("this script differs from the one that wrote the predictions; run predict again")
    rederived = predict(cells_path, script)
    if not predictions_match(rederived["cells"], predictions["cells"]):
        parser.error("re-deriving the predictions from the cell file gives different values")
    tier = load_tiers(args.seeds_file)[args.tier]
    check_seed_file(parser, args.tier, tier, args.seeds_file)
    if not 2 <= args.replicates <= len(tier):
        parser.error(f"--replicates must lie in [2, {len(tier)}]")
    git = git_state()
    if git["dirty"] and not args.allow_dirty:
        parser.error("the code differs from HEAD; the design asks for a committed cell file and script (or pass --allow-dirty, recorded)")
    torch.set_num_threads(1)
    seeds = list(tier[: args.replicates])
    launch_id = f"claim_s_fresh_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    launch_args = launch_arguments(args)
    record_launch(args.out, launch_id, launch_args, git, "local", None, None)
    started = time.time()
    results = simulate_cells(predictions["cells"], seeds, args.burn_in)
    report = {"report_schema": REPORT_SCHEMA, "launch_id": launch_id, "tier": args.tier, "platform": args.platform, "args": launch_args,
              "git": git, "allow_dirty": bool(args.allow_dirty), "seeds": seeds, "burn_in": args.burn_in,
              "predictions_file": args.predictions.resolve().relative_to(ROOT).as_posix(), "predictions_sha256": predictions_sha256,
              "cells_file": predictions["cells_file"], "cells_sha256": predictions["cells_sha256"], "script_sha256": predictions["script_sha256"],
              "seconds": time.time() - started, "cells": results}  # fmt: skip
    path = args.out / f"{launch_id}.json"
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nReport: {path.resolve().relative_to(ROOT).as_posix()}  sha256 {sha256(path)}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    report = json.loads(args.report.read_text(encoding="utf-8"))
    predictions_path = ROOT / report["predictions_file"]
    predictions = json.loads(predictions_path.read_text(encoding="utf-8")) | {"self_sha256": sha256(predictions_path)}
    result = score(report, predictions)
    result |= {"report": args.report.resolve().relative_to(ROOT).as_posix(), "report_sha256": sha256(args.report),
               "predictions_sha256": report["predictions_sha256"], "scorer_sha256": sha256(Path(__file__).resolve()), "tier": report["tier"]}  # fmt: skip
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    for name, value in result["verdicts"].items():
        if name != "root_brackets":
            print(f"{name}: {value}")
    for b in result["verdicts"]["root_brackets"]:
        print(f"root bracket instance {b['instance']} ({b['low']}, {b['high']}): {b['status']}")
    for name, fired in result["refutations"].items():
        print(f"{name}: {'FIRES' if fired else 'no'}")
    print(f"sign cells {result['sign_cells']}, resolved at the predicted sign {result['resolved_sign_cells']}; predicted-positive cells "
          f"{len(result['predicted_positive_cells'])}, agreeing {len(result['predicted_positive_agreeing'])}")  # fmt: skip
    print(f"seeds {result['seeds']}, family levels {result['family_levels']}")
    print(f"  {'id':>10} {'fam':>3} {'lam':>7} {'pred':>5} {'gap interval':>28} {'sign':>11} {'error interval':>22} {'accuracy':>11}")
    for r in result["per_cell"]:
        err = "" if r["error_interval"] is None else f"[{r['error_interval'][0]:+.3f}, {r['error_interval'][1]:+.3f}]"
        acc = r["accuracy"] or ""
        print(f"  {r['id']:>10} {r['family']:>3} {r['lam']:>7.4f} {r['predicted_sign']:>+5d} [{r['gap_interval'][0]:+.3e}, {r['gap_interval'][1]:+.3e}] "
              f"{r['sign']:>11} {err:>22} {acc:>11}")  # fmt: skip
    print(f"report {result['report_sha256']}, predictions {result['predictions_sha256']}, scorer {result['scorer_sha256']}, tier {result['tier']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    pr = sub.add_parser("predict", help="write the per-cell predictions under --out before any simulation")
    pr.add_argument("--cells", type=Path, required=True)
    pr.add_argument("--out", type=Path, default=Path("runs/sampling"))
    si = sub.add_parser("simulate", help="simulate every cell of a predictions file on dev seeds")
    si.add_argument("--predictions", type=Path, required=True)
    si.add_argument("--tier", default="dev", help="dev only")
    si.add_argument("--platform", default="local", help="label for the machine the run is on, not a personal name")
    si.add_argument("--replicates", type=int, default=100, help="the first seeds of the tier, one per replicate")
    si.add_argument("--burn-in", type=int, default=2000)
    si.add_argument("--seeds-file", type=Path, default=ROOT / "seeds.yaml")
    si.add_argument("--allow-dirty", action="store_true", help="run although the code differs from HEAD; the report records it")
    si.add_argument("--out", type=Path, default=Path("runs/sampling"))
    sc = sub.add_parser("score", help="score a report against the predictions it was simulated from")
    sc.add_argument("report", type=Path)
    sc.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.mode == "predict":
        return cmd_predict(args)
    if args.mode == "simulate":
        return cmd_simulate(args, parser)
    return cmd_score(args)


if __name__ == "__main__":
    sys.exit(main())
