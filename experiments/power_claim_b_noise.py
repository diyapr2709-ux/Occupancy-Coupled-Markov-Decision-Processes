"""Sizing for the draft Claim B noise-regime preregistration, from the 40-seed dev reports: a dev planning computation.

    python experiments/power_claim_b_noise.py runs/train/train_20261206_152835_235341.json ...

For each training report given and each noise level in it, the per-seed paired difference d = OC-SAC minus SAC in
the stochastic policy's expected failure rate (a diverged run takes the pooled worst over both agents, as line B's
paired comparison does), with its mean, sample SD, n and the correlation rho between the two agents' per-seed rates.
For the design it then prints, at the largest paired SD among the rows the draft names as planning rows (--plan, as
REPORT:NOISE), the smallest true difference a two-sided 0.05 paired t-test detects with 80% and 90% power at each
candidate seed count, the seed count needed for each candidate effect (m / 4, m / 2, m), and the half-width of the
90% interval an equivalence test at margin m would see. Then, for each planning row, the crossed seeds-and-episodes
design (experiments/crossed_design.py): the method-of-moments variance components of its (seeds x episodes) paired
differences, and the seeds needed at each candidate effect for 10, 20 and 40 evaluation episodes, which is what binds
when the episode term is large (resistance noise). Every value is computed from the reports it names; nothing here is
a result. Written as a new text and JSON file under runs/oc_sac_improvement/, headed by the reports' SHA-256.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_design import components, crossed_seeds_for_power  # noqa: E402
from stats import t_quantile  # noqa: E402
from train_agent import imbalance_kl  # noqa: E402

MARGIN = 0.01  # line B's m
SEED_COUNTS = (10, 20, 30, 40, 60, 80, 100)
EPISODE_COUNTS = (10, 20, 40)
INSTANCES = ((8, 5, 4, 2, 1), (4, 4, 4, 4, 4))


def paired(report: dict, sigma: float) -> dict:
    runs = [r for r in report["runs"] if r["sigma"] == sigma]
    rates = {(r["variant"], r["seed"]): (None if "diverged" in r else float(np.mean(r["expected_failure_rate"]))) for r in runs}
    seeds = sorted({s for (_, s) in rates})
    finished = [v for v in rates.values() if v is not None]
    worst = max(finished) if finished else float("nan")
    oc = np.array([worst if rates.get(("oc-sac", s)) is None else rates[("oc-sac", s)] for s in seeds])
    sac = np.array([worst if rates.get(("sac", s)) is None else rates[("sac", s)] for s in seeds])
    d = oc - sac
    by_episode = {(r["variant"], r["seed"]): np.asarray(r["expected_failure_rate"], dtype=float) for r in runs if "diverged" not in r}
    grid = np.array([by_episode[("oc-sac", s)] - by_episode[("sac", s)] for s in seeds if ("oc-sac", s) in by_episode and ("sac", s) in by_episode])
    return {"n": len(d), "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "rho": float(np.corrcoef(oc, sac)[0, 1]),
            "diverged": sum(1 for v in rates.values() if v is None), "components": components(grid)}  # fmt: skip


def power(delta: float, sd: float, n: int) -> float:
    """Power of a two-sided 0.05 paired t-test at true mean difference delta, by the noncentral t's normal approximation."""
    from math import erf, sqrt

    crit = t_quantile(0.975, n - 1)
    shift = abs(delta) * sqrt(n) / sd
    return 0.5 * (1 + erf((shift - crit) / sqrt(2)))


def detectable(sd: float, n: int, target: float) -> float:
    low, high = 0.0, 1.0
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if power(mid, sd, n) < target else (low, mid)
    return high


def seeds_needed(delta: float, sd: float, target: float) -> int:
    n = 3
    while power(delta, sd, n) < target and n < 100_000:
        n += 1
    return n


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--plan", nargs="+", required=True, metavar="REPORT:NOISE", help="planning rows: report file name and noise level")
    parser.add_argument("--out", type=Path, default=Path("runs/oc_sac_improvement"))
    args = parser.parse_args()
    rows, lines = {}, ["Claim B noise-regime sizing from dev reports (a planning computation, not a result); d = OC-SAC minus SAC"]
    for path in args.reports:
        report = json.loads(path.read_text())
        lines.append(f"{path.as_posix()} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
        a = report["args"]
        label = " ".join(a.get("set", [])) + (" | oc-sac " + " ".join(a["set_oc_sac"]) if a.get("set_oc_sac") else "") + (
            " | sac " + " ".join(a["set_sac"]) if a.get("set_sac") else "")
        for sigma in sorted({r["sigma"] for r in report["runs"]}):
            p = paired(report, sigma)
            rows[f"{path.name}:{sigma}"] = {"settings": label, "quarters": a["quarters"], **p}
            lines.append(f"  noise {sigma}, {a['quarters']} decisions, {label}: n {p['n']}, mean d {p['mean']:+.5f}, SD {p['sd']:.5f},"
                         f" rho {p['rho']:.3f}, diverged {p['diverged']}")  # fmt: skip
    plan = [rows[key] for key in args.plan]
    sd = max(r["sd"] for r in plan)
    lines.append(f"planning SD: the largest paired SD among {', '.join(args.plan)} = {sd:.5f}")
    design = {"planning_sd": sd, "margin": MARGIN, "detectable": {}, "seeds_needed": {}, "equivalence_half_width_90": {}}
    for n in SEED_COUNTS:
        d80, d90 = detectable(sd, n, 0.8), detectable(sd, n, 0.9)
        half = t_quantile(0.95, n - 1) * sd / np.sqrt(n)
        design["detectable"][n] = {"power_0.8": d80, "power_0.9": d90}
        design["equivalence_half_width_90"][n] = half
        lines.append(f"  n {n}: smallest detectable |d| at 80% power {d80:.5f} ({d80 / MARGIN:.2f} m), at 90% {d90:.5f} ({d90 / MARGIN:.2f} m);"
                     f" 90% half-width {half:.5f} ({half / MARGIN:.2f} m)")  # fmt: skip
    for label, delta in (("m/4", MARGIN / 4), ("m/2", MARGIN / 2), ("m", MARGIN)):
        need = {"power_0.8": seeds_needed(delta, sd, 0.8), "power_0.9": seeds_needed(delta, sd, 0.9)}
        design["seeds_needed"][label] = need
        lines.append(f"  true |d| = {label} = {delta:.4f}: seeds needed {need['power_0.8']} (80%), {need['power_0.9']} (90%)")
    for row in plan:
        need = {"power_0.8": seeds_needed(row["mean"], sd, 0.8), "power_0.9": seeds_needed(row["mean"], sd, 0.9)}
        lines.append(f"  if the true |d| were a planning row's dev mean {abs(row['mean']):.5f} ({row['settings']}): seeds needed"
                     f" {need['power_0.8']} (80%), {need['power_0.9']} (90%); dev means are biased by the regime's choice")  # fmt: skip
    design["crossed"] = {}
    for key in args.plan:
        parts = rows[key]["components"]
        need = {f"{label} at {e} episodes": crossed_seeds_for_power(delta, parts, e)
                for label, delta in (("m", MARGIN), ("m/2", MARGIN / 2), ("m/4", MARGIN / 4)) for e in EPISODE_COUNTS}  # fmt: skip
        design["crossed"][key] = {"var_seed": parts["var_seed"], "var_episode": parts["var_episode"], "var_residual": parts["var_residual"],
                                  "seeds_needed_80": need}  # fmt: skip
        lines.append(f"  crossed, {key}: s2 seed {parts['var_seed']:.2e}, episode {parts['var_episode']:.2e}, residual {parts['var_residual']:.2e};"
                     " seeds for 80% power: " + ", ".join(f"{k} {'-' if v is None else v}" for k, v in need.items()))  # fmt: skip
    for sizes in INSTANCES:
        lines.append(f"  instance K {sum(sizes)}, M {len(sizes)}, class sizes {sizes}: imbalance KL {imbalance_kl(sizes):.4f} nats")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    for suffix, body in ((".txt", text), (".json", json.dumps({"rows": rows, "design": design}, indent=2))):
        path = args.out / f"power_claim_b_noise_{stamp}{suffix}"
        if path.exists():
            raise FileExistsError(f"{path} exists; a computation is never rewritten")
        path.write_text(body, encoding="utf-8", newline="\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
