"""The addendum reading of the value-of-coupling reports, under the rules of decisions/2026-12-07-value-of-coupling.md
(addenda 1-3), fixed before any outcome.

    .venv/bin/python experiments/read_value_of_coupling.py --planner runs/value_of_coupling/planner_A.json [planner_B.json ...]
    .venv/bin/python experiments/read_value_of_coupling.py --ablation runs/value_of_coupling/ablation_C.json

Planner reports (experiments/sweep_value_of_coupling.py) are merged by cell and evaluation episode. A policy evaluated
in two reports on the same cell must give the same per-episode values bit for bit (the planners and environment are
deterministic given the episode seed); where it does not, the calibrated replanner of the later report is not paired
with the earlier aware replanner and its reading is withheld. Arm 1, per instance, noise level and cell:

  - the calibrated memoryless replanner minus the aware replanner (primary, C5) and the uncalibrated memoryless
    replanner minus the aware replanner (beside it), paired by episode: mean, 95% t-interval, reading, material
    reading against m = 5% of the aware gain over uniform (A2), sign counts (A6), IQM, P over all pairs (secondary),
    and the memoryless replanner's share of the aware gain as a ratio of means with a bootstrap interval (A4);
  - a floor: a cell whose aware gain over uniform is below 0.01 is excluded (A3);
  - "greedy beats aware" where greedy minus aware lies below 0 (A7);
  - growth along lam and delay for both gaps, with the amended verdict (A5) and rows holding an excluded or
    uncalibrated cell read "incomplete";
  - the fitted memoryless law per cell and the check that it recovers the true rates at the noise-free control (C4');
  - the model-learning replanner (addendum 5): d_learn = learner minus aware under the same rules, the bug check that
    its fit is exact at noise 0 on all 20 episodes (E5), and per cell the fewest exploration episodes from which the
    fit recovers the truth at every larger subset tried;
  - with the delay-aware replanners (addendum 4): d_lam = delay-aware minus aware and d_delay = memoryless minus
    delay-aware, within one calibration status, under the same rules, and the checks of D4 (the uncalibrated
    delay-aware replanner's d_lam exactly 0 at lam 0; the lagged fit exact at lam 0 without noise).

Ablation reports (experiments/train_mdp_ablation.py), per noise level and agent: the control read as equivalence
within m_ctrl (B2), d(cell) - d(control) with a Welch interval and a material reading (B3), d recomputed with diverged
runs scored at uniform (B5), differing runs-learned counts named (B6), cells where both views trail greedy flagged
under noise (B7), and the prediction reread (B10).

Writes runs/value_of_coupling/addendum_<time>.txt and .json, naming every report read with its SHA-256; nothing is
rewritten.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from learned_model import LEARNER, SUBSETS
from plain_mdp import CALIBRATED_DELAY_AWARE_REPLANNER, CALIBRATED_REPLANNER, DELAY_AWARE_REPLANNER, MEMORYLESS_REPLANNER
from stats import t_quantile
from train_agent import REPLANNER, ROOT, iqm, probability_of_improvement

AWARE = "aware replanner"
MATERIAL_SHARE = 0.05  # A2, B2, B3: material size as a share of the aware replanner's gain over uniform in the cell
FLOOR = 0.01  # A3: a cell whose aware gain over uniform is below this is excluded
CONTROL = (0.0, 0)
TRUE_LAW = {"background": 0.0, "response": 0.10, "reversion": 0.05}  # line B's kappa and delta: what C4' recovers
CHECK_TOLERANCE = 1e-9
BOOTSTRAP = 10_000
COMPARATORS = (CALIBRATED_REPLANNER, MEMORYLESS_REPLANNER, CALIBRATED_DELAY_AWARE_REPLANNER, DELAY_AWARE_REPLANNER, LEARNER)  # each read against the aware replanner
DROP_DELAY = ((CALIBRATED_REPLANNER, CALIBRATED_DELAY_AWARE_REPLANNER), (MEMORYLESS_REPLANNER, DELAY_AWARE_REPLANNER))  # d_delay = first minus second
CALIBRATED = (CALIBRATED_REPLANNER, CALIBRATED_DELAY_AWARE_REPLANNER, LEARNER)  # withheld together on a reproduction mismatch
ABLATION_CONTRASTS = (("plain-mdp", "full"), ("plain-mdp-native", "full"), ("plain-mdp-native", "plain-mdp"))  # (view, minus view)


def t_interval(values, level: float = 0.95) -> list[float]:
    """Two-sided Student-t interval of the mean; zero width when every value is equal."""
    v = np.asarray(values, dtype=float)
    half = t_quantile(0.5 + level / 2, v.size - 1) * v.std(ddof=1) / math.sqrt(v.size)
    return [float(v.mean() - half), float(v.mean() + half)]


def reading(ci: list[float] | None) -> str:
    if ci is None:
        return "no interval"
    return "larger" if ci[0] > 0 else "smaller" if ci[1] < 0 else "no evidence"


def material(ci: list[float] | None, m: float) -> str:
    """A2: the reading, and whether the interval clears the material size m on its side."""
    base = reading(ci)
    if base == "larger":
        return "larger, material" if ci[0] > m else "larger, below material size"
    if base == "smaller":
        return "smaller, material" if ci[1] < -m else "smaller, below material size"
    return base


def welch(a, b) -> list[float] | None:
    """95% Welch interval of mean(b) - mean(a); None without two values a side or without any spread."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        return None
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    if va + vb == 0:
        return None
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    half = t_quantile(0.975, df) * math.sqrt(va + vb)
    return [float(b.mean() - a.mean() - half), float(b.mean() - a.mean() + half)]


def ratio_of_means(numerator, denominator, seed: int = 0) -> dict:
    """A4: mean(numerator) / mean(denominator) with a percentile 95% interval over episodes resampled together."""
    num, den = np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
    idx = np.random.default_rng(seed).integers(num.size, size=(BOOTSTRAP, num.size))
    boot = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    return {"value": float(num.mean() / den.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def gap(comparator, aware, uniform, m: float) -> dict:
    """One memoryless replanner against the aware one on a cell, paired by episode."""
    d = np.asarray(comparator) - np.asarray(aware)
    ci = t_interval(d)
    return {
        "mean": float(d.mean()), "ci95": ci, "reading": reading(ci), "material_reading": material(ci, m), "iqm": iqm(d),
        "episodes_where_aware_fails_less": int(np.sum(d > 0)), "episodes_tied": int(np.sum(d == 0)), "n": int(d.size),
        "probability_aware_fails_less_all_pairs": probability_of_improvement(aware, comparator),
        "share_of_aware_gain": ratio_of_means(np.asarray(uniform) - np.asarray(comparator), np.asarray(uniform) - np.asarray(aware)),
    }  # fmt: skip


def pair_gap(a, b, m: float) -> dict:
    """a minus b, paired by episode: mean, 95% t-interval, readings, sign counts and IQM (d_delay of addendum 4)."""
    d = np.asarray(a) - np.asarray(b)
    ci = t_interval(d)
    return {"mean": float(d.mean()), "ci95": ci, "reading": reading(ci), "material_reading": material(ci, m), "iqm": iqm(d),
            "episodes_where_second_fails_less": int(np.sum(d > 0)), "episodes_tied": int(np.sum(d == 0)), "n": int(d.size)}  # fmt: skip


def trend(points: list[tuple[str, np.ndarray | None]]) -> dict:
    """A5: adjacent and end-to-end contrasts paired by episode, and the verdict; a missing point makes it incomplete."""
    if any(d is None for _, d in points):
        return {"verdict": "incomplete", "missing": [label for label, d in points if d is None]}

    def contrast(a, b):
        ci = t_interval(b[1] - a[1])
        return {"from": a[0], "to": b[0], "mean": float(np.mean(b[1] - a[1])), "ci95": ci, "reading": reading(ci)}

    adjacent = [contrast(a, b) for a, b in zip(points, points[1:])]
    end = contrast(points[0], points[-1])
    steps = {c["reading"] for c in adjacent}
    opposite = {"larger": "smaller", "smaller": "larger"}.get(end["reading"])
    if ("larger" in steps and "smaller" in steps) or (opposite is not None and opposite in steps):
        verdict = "non-monotone"
    elif end["reading"] == "larger":
        verdict = "grows"
    elif end["reading"] == "smaller":
        verdict = "shrinks"
    else:
        verdict = "no evidence"
    return {"adjacent": adjacent, "end_to_end": end, "verdict": verdict}


def merge_planner_reports(reports: list[tuple[str, dict]]) -> tuple[dict, dict, list[str]]:
    """(cell key -> label -> per-episode rates), (cell key -> calibration), and the problems met while merging.

    A cell key is (class sizes, lam, delay, sigma); calibrations are keyed by (cell key, group). Every report must share
    its evaluation episodes. A label met twice on a cell must agree bit for bit; a disagreement is listed, and every
    calibrated replanner is then withheld (C6).
    """
    episodes = {json.dumps(r["evaluation_episode_seeds"]) for _, r in reports}
    if len(episodes) != 1:
        raise ValueError(f"the planner reports were evaluated on different episodes: {sorted(episodes)}")
    rates: dict[tuple, dict[str, np.ndarray]] = {}
    calibration: dict[tuple, dict] = {}
    problems = []
    for name, report in reports:
        for result in report["results"]:
            sizes, lam, delay, sigma = result["cell"]
            key = (tuple(sizes), lam, delay, sigma)
            if "calibration" in result:
                calibration[(key, result["group"])] = result["calibration"]
            if "learned" in result:
                calibration[(key, result["group"])] = result["learned"]
            for label, stats in result["policies"].items():
                values = np.asarray(stats["expected_failure_rate"], dtype=float)
                if label in rates.setdefault(key, {}):
                    if not np.array_equal(rates[key][label], values):
                        problems.append(f"{label} on {key} differs between reports (latest {name})")
                    continue
                rates[key][label] = values
    if problems:
        for key in rates:
            for label in CALIBRATED:
                rates[key].pop(label, None)
    return rates, calibration, problems


def read_planners(rates: dict, calibration: dict) -> dict:
    """Arm 1 under the addenda, per instance and noise level."""
    out = {}
    blocks = sorted({(key[0], key[3]) for key in rates})
    for sizes, sigma in blocks:
        keys = sorted(k for k in rates if k[0] == sizes and k[3] == sigma)
        lams, delays = sorted({k[1] for k in keys}), sorted({k[2] for k in keys})
        cells, gaps = {}, {label: {} for label in COMPARATORS}
        for key in keys:
            r = rates[key]
            if AWARE not in r or "uniform" not in r:
                continue
            headroom = r["uniform"] - r[AWARE]
            m = MATERIAL_SHARE * float(headroom.mean())
            cell = {"aware_gain_over_uniform": float(headroom.mean()), "material_size": m, "excluded": bool(headroom.mean() < FLOOR),
                    "calibration": {label: calibration[(key, label)] for label in CALIBRATED if (key, label) in calibration and label != LEARNER},
                    "learned": learning_summary(calibration.get((key, LEARNER)))}  # fmt: skip
            if "greedy" in r:
                greedy = t_interval(r["greedy"] - r[AWARE])
                cell["greedy_minus_aware"] = {"mean": float(np.mean(r["greedy"] - r[AWARE])), "ci95": greedy}
                cell["greedy_beats_aware"] = greedy[1] < 0
            for label in COMPARATORS:
                if label in r:
                    cell[label] = gap(r[label], r[AWARE], r["uniform"], m)
                    if not cell["excluded"]:
                        gaps[label][(key[1], key[2])] = r[label] - r[AWARE]
            for first, second in DROP_DELAY:
                if first in r and second in r:
                    cell[f"{first} minus {second}"] = pair_gap(r[first], r[second], m)
            cells[f"{key[1]}|{key[2]}"] = cell
        growth = {}
        for label, d in gaps.items():
            if not d:
                continue
            growth[label] = {
                "along_lam_by_delay": {str(delay): trend([(f"lam {lam}", d.get((lam, delay))) for lam in lams]) for delay in delays},
                "along_delay_by_lam": {str(lam): trend([(f"delay {delay}", d.get((lam, delay))) for delay in delays]) for lam in lams},
            }
            for axis in ("along_lam_by_delay", "along_delay_by_lam"):
                growth[label][f"{axis}_all_grow"] = all(t["verdict"] == "grows" for t in growth[label][axis].values())
        out[f"class sizes {list(sizes)}, noise {sigma}"] = {"cells": cells, "growth": growth}
    return out


def calibration_check(calibration: dict) -> dict:
    """C4' and D4: wherever the fitted law is exact (noise 0, lam 0, and delay 0 for the memoryless fit, any delay for
    the delay-aware fit) it equals the instance's own to CHECK_TOLERANCE."""
    checked, worst = 0, 0.0
    for ((sizes, lam, delay, sigma), group), fit in calibration.items():
        if group == LEARNER:
            continue  # checked by learner_check
        exact = lam == 0.0 and sigma == 0.0 and (delay == 0 or group == CALIBRATED_DELAY_AWARE_REPLANNER)
        if not exact:
            continue
        checked += 1
        if fit.get("failed"):
            worst = float("inf")
            continue
        worst = max(worst, *(abs(v - TRUE_LAW[name]) for name in TRUE_LAW for v in fit[name]))
    return {"cells": checked, "max_abs_error": worst if checked else None, "passed": (worst <= CHECK_TOLERANCE) if checked else None}


def learning_summary(learned: dict | None) -> dict | None:
    """The learner's fit on all its episodes and, from the subset refits, the fewest episodes from which every larger
    subset tried recovers the truth (None if even all of them do not)."""
    if learned is None:
        return None
    sizes = [n for n in SUBSETS if str(n) in learned["subsets"]]
    needed = None
    for n in reversed(sizes):
        if not learned["subsets"][str(n)]["recovered"]:
            break
        needed = n
    fit = learned["fit"]
    return {"fit": {k: fit[k] for k in ("delay", "lam", "kappa", "delta", "failed")}, "truth": learned["truth"],
            "recovered_with_all": bool(learned["subsets"][str(sizes[-1])]["recovered"]) if sizes else None, "episodes_needed": needed}  # fmt: skip


def learner_check(calibration: dict) -> dict:
    """E5: at noise 0 the fit on all exploration episodes is exact in every cell: the true delay and lam, and kappa and
    delta within CHECK_TOLERANCE."""
    checked, failures = 0, []
    for ((sizes, lam, delay, sigma), group), learned in calibration.items():
        if group != LEARNER or sigma != 0.0:
            continue
        checked += 1
        fit, truth = learned["fit"], learned["truth"]
        exact = (fit["delay"] == truth["delay"] and fit["lam"] == truth["lam"]
                 and max(abs(a - b) for a, b in zip(fit["kappa"] + fit["delta"], truth["kappa"] + truth["delta"])) <= CHECK_TOLERANCE)  # fmt: skip
        if not exact:
            failures.append([list(sizes), lam, delay])
    return {"cells": checked, "failures": failures, "passed": (not failures) if checked else None}


def delay_aware_check(rates: dict) -> dict:
    """D4: at lam = 0 the uncalibrated delay-aware model is the true one, so its failures equal the aware replanner's."""
    cells = [k for k, r in rates.items() if k[1] == 0.0 and DELAY_AWARE_REPLANNER in r and AWARE in r]
    exact = [bool(np.array_equal(rates[k][DELAY_AWARE_REPLANNER], rates[k][AWARE])) for k in cells]
    return {"cells": len(cells), "passed": all(exact) if cells else None}


def read_ablation(report: dict) -> dict:
    """Arm 2 under addendum 1's B rules, per noise level, agent and contrast of views the report ran: plain-mdp minus
    full (keyed "noise S, AGENT"), and, with the native view of proposal (c), plain-mdp-native minus full and
    plain-mdp-native minus plain-mdp (keyed "noise S, AGENT, VIEW minus OTHER")."""
    out = {}
    runs = report["runs"]
    present = {r["view"] for r in runs}
    contrasts = [c for c in ABLATION_CONTRASTS if set(c) <= present]
    for sigma, cells_baselines in report["baselines"].items():
        s = float(sigma)
        for variant in sorted({r["variant"] for r in runs}):
            for view, other in contrasts:
                block = read_contrast(runs, cells_baselines, s, variant, view, other)
                name = f"noise {sigma}, {variant}" if (view, other) == ABLATION_CONTRASTS[0] else f"noise {sigma}, {variant}, {view} minus {other}"
                out[name] = block
    return out


def read_contrast(runs: list[dict], cells_baselines: dict, s: float, variant: str, view: str, other: str) -> dict:
    """d = view minus other, paired by seed, per cell; the control as equivalence (B2), d(cell) - d(control) (B3), the
    diverged-as-uniform sensitivity (B5), runs learned (B6), the greedy flag (B7) and the reread prediction (B10)."""
    per_cell = {}
    for cell_name, base in cells_baselines.items():
        lam, delay = (float(cell_name.split(":")[0]), int(cell_name.split(":")[1]))
        uniform = float(np.mean(base["uniform"]["expected_failure_rate"]))
        aware = float(np.mean(base[REPLANNER]["expected_failure_rate"]))
        greedy = float(np.mean(base["greedy"]["expected_failure_rate"]))
        mine = [r for r in runs if (r["variant"], r["lam"], r["delay"], r["sigma"]) == (variant, lam, delay, s)]
        views = {}
        for v in (other, view):
            rows = {r["seed"]: r for r in mine if r["view"] == v}
            done = {seed: float(np.mean(r["expected_failure_rate"])) for seed, r in rows.items() if "diverged" not in r}
            itt = {seed: done.get(seed, uniform) for seed in rows}  # B5: a diverged run scored at uniform's rate
            learned = sum(1 for x in done.values() if (uniform - x) / (uniform - aware) > 0.5)
            trails = t_interval(np.array(list(done.values())) - greedy)[0] > 0 if len(done) > 1 else None
            views[v] = {"done": done, "itt": itt, "runs": len(rows), "runs_learned": learned, "trails_greedy": trails}
        shared = sorted(set(views[other]["done"]) & set(views[view]["done"]))
        both = sorted(set(views[other]["itt"]) & set(views[view]["itt"]))
        d = np.array([views[view]["done"][k] - views[other]["done"][k] for k in shared])
        d_itt = np.array([views[view]["itt"][k] - views[other]["itt"][k] for k in both])
        m = MATERIAL_SHARE * (uniform - aware)
        ci = t_interval(d) if d.size > 1 else None
        ci_itt = t_interval(d_itt) if d_itt.size > 1 else None
        entry = {
            "contrast": f"{view} minus {other}", "d": d.tolist(), "seeds": shared, "mean": float(d.mean()) if d.size else None, "ci95": ci,
            "material_size": m, "reading": material(ci, m), "sign_count_second_fails_less": int(np.sum(d > 0)), "n": int(d.size),
            "diverged_scored_at_uniform": {"mean": float(d_itt.mean()) if d_itt.size else None, "ci95": ci_itt, "reading": material(ci_itt, m)},
            "runs_learned": {v: f"{views[v]['runs_learned']} of {views[v]['runs']}" for v in views},
            "learned_counts_differ": views[other]["runs_learned"] != views[view]["runs_learned"],
            "both_views_trail_greedy": bool(s > 0 and views[other]["trails_greedy"] and views[view]["trails_greedy"]),
        }  # fmt: skip
        if (lam, delay) == CONTROL and d.size > 1:
            lo90, hi90 = t_interval(d, level=0.90)
            # equivalence within the material margin takes precedence: a detectable but immaterial control effect
            # is subtracted by d(cell) - d(control) and named, not treated as a failure
            entry["control"] = ("holds" if -m < lo90 and hi90 < m else "fails" if reading(ci) != "no evidence" else "inconclusive")
            entry["control_nonzero"] = reading(ci) != "no evidence"
            entry["ci90"] = [lo90, hi90]
        per_cell[cell_name] = entry
    control_name = next((c for c in per_cell if (float(c.split(":")[0]), int(c.split(":")[1])) == CONTROL), None)
    control = per_cell[control_name] if control_name else None
    attributable = {}
    if control is not None:
        for cell_name, entry in per_cell.items():
            if cell_name == control_name:
                continue
            ci = welch(control["d"], entry["d"])
            diff = float(np.mean(entry["d"]) - np.mean(control["d"])) if entry["d"] and control["d"] else None
            attributable[cell_name] = {"mean": diff, "ci95": ci, "reading": material(ci, entry["material_size"])}
    status = control.get("control") if control else None
    prediction = None
    if control is not None and {"0.8:1", "0.9:3"} <= set(attributable):
        prediction = bool(status == "holds" and all(attributable[c]["reading"].startswith("larger") for c in ("0.8:1", "0.9:3")))
    return {"cells": per_cell, "control": status, "attributable_d_minus_control": attributable, "prediction_holds": prediction}


def _ci(ci) -> str:
    return "[no interval]" if ci is None else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def text(planner: dict | None, check: dict | None, delay_check: dict | None, learn_check: dict | None, problems: list[str], ablation: dict | None,
         sources: list[dict]) -> str:  # fmt: skip
    lines = ["Addendum reading (decisions/2026-12-07-value-of-coupling.md, addenda 1-3); dev diagnostics, never a result.",
             "Reports read: " + "; ".join(f"{s['path']} sha256 {s['sha256'][:12]}" for s in sources)]  # fmt: skip
    if planner is not None:
        lines.append(f"\nArm 1: the cost of planning on a memoryless model (calibrated: primary; uncalibrated: beside), against the aware replanner")
        lines.append(f"  calibration check (C4', D4) where the fitted law is exact: {check}")
        lines.append(f"  delay-aware check (D4), uncalibrated d_lam exactly 0 at lam 0: {delay_check}")
        lines.append(f"  learner check (E5), exact fit at noise 0 on all exploration episodes: {learn_check}")
        lines.append(f"  merge problems: {problems or 'none'}")
        for block_name, block in planner.items():
            lines.append(f"\n{block_name}")
            for cell_name, c in block["cells"].items():
                head = f"  lam|delay {cell_name:7} aware gain {c['aware_gain_over_uniform']:.4f} m {c['material_size']:.4f}"
                head += "  EXCLUDED (below floor)" if c["excluded"] else ""
                head += "  GREEDY BEATS AWARE: not read as a value of the coupling" if c.get("greedy_beats_aware") else ""
                lines.append(head)
                for label in COMPARATORS:
                    if label not in c:
                        why = c["calibration"].get(label, {}).get("failed")
                        if label in (CALIBRATED_REPLANNER, MEMORYLESS_REPLANNER) or why:
                            lines.append(f"    {label:32} not available{': calibration failed, ' + why if why else ''}")
                        continue
                    g = c[label]
                    share = g["share_of_aware_gain"]
                    lines.append(f"    {label:32} d {g['mean']:+.4f} {_ci(g['ci95'])} {g['material_reading']:28} aware less {g['episodes_where_aware_fails_less']}/{g['n']}"
                                 f" tied {g['episodes_tied']}  IQM {g['iqm']:+.4f}  share of aware gain {share['value']:.3f} {_ci(share['ci95'])}")  # fmt: skip
                for first, second in DROP_DELAY:
                    g = c.get(f"{first} minus {second}")
                    if g:
                        lines.append(f"    d_delay {first} - {second}: {g['mean']:+.4f} {_ci(g['ci95'])} {g['material_reading']}"
                                     f"  delay-aware less {g['episodes_where_second_fails_less']}/{g['n']} tied {g['episodes_tied']}  IQM {g['iqm']:+.4f}")  # fmt: skip
                if c.get("learned"):
                    lr = c["learned"]
                    lines.append(f"    learned model: delay {lr['fit']['delay']} lam {lr['fit']['lam']:.2f} kappa " + ", ".join(f"{v:.4f}" for v in lr["fit"]["kappa"])
                                 + " delta " + ", ".join(f"{v:.4f}" for v in lr["fit"]["delta"]) + f"; recovered with all episodes: {lr['recovered_with_all']};"
                                 f" episodes needed: {lr['episodes_needed']}{'; FIT FAILED: ' + lr['fit']['failed'] if lr['fit']['failed'] else ''}")  # fmt: skip
                for label, fit in c["calibration"].items():
                    if not fit.get("failed"):
                        lines.append(f"    fitted law ({label}): background " + ", ".join(f"{v:.4f}" for v in fit["background"]) + "; response "
                                     + ", ".join(f"{v:.4f}" for v in fit["response"]) + "; reversion " + ", ".join(f"{v:.4f}" for v in fit["reversion"]))  # fmt: skip
            for label, g in block["growth"].items():
                for axis in ("along_lam_by_delay", "along_delay_by_lam"):
                    verdicts = {k: t["verdict"] for k, t in g[axis].items()}
                    lines.append(f"  growth of {label} {axis.replace('_', ' ')}: {verdicts}; all grow: {g[axis + '_all_grow']}")
    if ablation is not None:
        lines.append("\nArm 2: what observing the visible and pending occupancy is worth to a model-free agent at matched temperature (B1, B4)")
        for name, block in ablation.items():
            nonzero = any(e.get("control_nonzero") for e in block["cells"].values())
            lines.append(f"\n{name}: control {block['control']}{' (nonzero but within the margin, subtracted below)' if block['control'] == 'holds' and nonzero else ''};"
                         f" prediction (B10) holds: {block['prediction_holds']}")  # fmt: skip
            for cell_name, e in block["cells"].items():
                extra = f" control 90% {_ci(e['ci90'])} vs +/-{e['material_size']:.4f}" if "ci90" in e else ""
                mean = f"{e['mean']:+.4f}" if e["mean"] is not None else "n/a"
                second = e["contrast"].split(" minus ")[1]
                lines.append(f"  cell {cell_name:7} {e['contrast']} {mean} {_ci(e['ci95'])} {e['reading']}{extra}; {second} lower on {e['sign_count_second_fails_less']}/{e['n']};"
                             f" diverged at uniform: {e['diverged_scored_at_uniform']['reading']}; learned {e['runs_learned']}"
                             f"{' (counts differ)' if e['learned_counts_differ'] else ''}{'; BOTH VIEWS TRAIL GREEDY: not read as value' if e['both_views_trail_greedy'] else ''}")  # fmt: skip
            for cell_name, a in block["attributable_d_minus_control"].items():
                mean = f"{a['mean']:+.4f}" if a["mean"] is not None else "n/a"
                lines.append(f"  d({cell_name}) - d(control): {mean} {_ci(a['ci95'])} -> {a['reading']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", type=Path, nargs="*", default=[], help="planner reports of experiments/sweep_value_of_coupling.py, earliest first")
    parser.add_argument("--ablation", type=Path, help="a report of experiments/train_mdp_ablation.py")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "value_of_coupling")
    args = parser.parse_args()
    if not args.planner and args.ablation is None:
        parser.error("name at least one report")
    sources, planner, check, delay_check, learn_check, problems, ablation = [], None, None, None, None, [], None
    for path in [*args.planner, *([args.ablation] if args.ablation else [])]:
        sources.append({"path": path.resolve().relative_to(ROOT).as_posix() if path.resolve().is_relative_to(ROOT) else path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})  # fmt: skip
    if args.planner:
        reports = [(p.name, json.loads(p.read_text(encoding="utf-8"))) for p in args.planner]
        rates, calibration, problems = merge_planner_reports(reports)
        planner, check, delay_check, learn_check = read_planners(rates, calibration), calibration_check(calibration), delay_aware_check(rates), learner_check(calibration)
    if args.ablation:
        ablation = read_ablation(json.loads(args.ablation.read_text(encoding="utf-8")))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    body = text(planner, check, delay_check, learn_check, problems, ablation, sources)
    record = {"sources": sources, "calibration_check": check, "delay_aware_check": delay_check, "learner_check": learn_check, "merge_problems": problems,
              "planner": planner, "ablation": ablation}  # fmt: skip
    with open(args.out / f"addendum_{stamp}.json", "x", encoding="utf-8", newline="\n") as fh:  # "x": never overwrite
        json.dump(record, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(args.out / f"addendum_{stamp}.txt", "x", encoding="utf-8", newline="\n") as fh:
        fh.write(body)
    print(body)
    if check is not None and check["passed"] is False:
        print("STOP: a calibration does not recover the true law where it is exact (C4', D4); this is a bug", file=sys.stderr)
        return 1
    if learn_check is not None and learn_check["passed"] is False:
        print(f"STOP: the learned model is not exact at noise 0 in cells {learn_check['failures']} (E5); this is a bug", file=sys.stderr)
        return 1
    if delay_check is not None and delay_check["passed"] is False:
        print("STOP: the uncalibrated delay-aware replanner differs from the aware one at lam 0 (D4); this is a bug", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
