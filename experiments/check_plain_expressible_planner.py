"""A memoryless planner the plain view can express, against the value-of-coupling learners (addendum 6 of
decisions/2026-12-07-value-of-coupling.md).

P* gives one drug per quarter, chosen by a memoryless replanner that plans every quarter from scratch. Its action is a
function of the true resistance and the quarter only, both of which the plain view carries, so a plain-view agent could
express it. The repository's memoryless replanner cannot serve here: it mixes drugs within a quarter and warm-starts
each replan from its previous plan.

P* (and, descriptively, the same planner without the one-drug restriction) is evaluated on the evaluation episodes of
the given train_mdp_ablation reports, built exactly as that driver builds its references. Each learned configuration's
per-episode mean over its seeds is then compared with P*, paired by episode, with a 95% t-interval over the episodes:
g_plain = plain-view learner - P*, g_full = full-view learner - P*. Myopic greedy is re-evaluated on the same episodes
and must reproduce the report's values exactly, which checks that the episodes are the same.

    .venv/bin/python experiments/check_plain_expressible_planner.py --tier dev \
        --reports runs/value_of_coupling/ablation_<a>.json [...] --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plain_mdp import MemorylessReplanner  # noqa: E402
from train_agent import ROOT, _rollouts, committed_per_quarter, load_tiers, make_env  # noqa: E402
from train_mdp_ablation import t_ci95  # noqa: E402

CELLS = ((0.8, 1), (0.9, 3), (0.0, 0))
FRESH = "fresh memoryless replanner"
P_STAR = f"{FRESH}[one drug per quarter]"
READ = {"oc-sac": 0.03, "sac": 0.1}  # the val selections, read under F4; other alphas are descriptive


class FreshMemorylessReplanner(MemorylessReplanner):
    """MemorylessReplanner that plans every quarter from scratch: no warm start from its previous plan, and the random
    starts redrawn from the planner's seed each time, so its action depends on the true resistance and the quarter only
    (the memoryless model replaces the occupancy by the current share and has no pending quarters)."""

    def __init__(self, env, name: str = FRESH, **planner_settings):
        super().__init__(env, name=name, **planner_settings)

    def _replan(self, quarter: int, info: dict) -> None:
        self._plan = None
        self._generator.manual_seed(self.seed)
        super()._replan(quarter, info)


def evaluate(job: tuple) -> dict:
    """Per-episode expected failure rates of one policy on one cell's evaluation episodes."""
    from ocmdp.baselines.heuristics import MyopicGreedy
    from ocmdp.eval.metrics import expected_failure_rate

    cell, kind, episodes, first_episode, sizes = job
    lam, delay = cell
    env = make_env(0.0, sizes, delay=delay, lam=lam)
    policy = {"greedy": lambda: MyopicGreedy(), FRESH: lambda: FreshMemorylessReplanner(env),
              P_STAR: lambda: committed_per_quarter(FreshMemorylessReplanner(env))}[kind]()  # fmt: skip
    rates = [expected_failure_rate(log) for log in _rollouts(env, policy, episodes, first_episode)]
    return {"cell": f"{lam}:{delay}", "policy": kind, "expected_failure_rate": rates}


def learner_by_episode(report: dict, view: str, variant: str, cell: str) -> np.ndarray | None:
    """(episodes,) a learned configuration's mean over its seeds on each evaluation episode, noise 0."""
    lam, delay = cell.split(":")
    rows = [r["expected_failure_rate"] for r in report["runs"]
            if r["view"] == view and r["variant"] == variant and float(r["lam"]) == float(lam) and int(r["delay"]) == int(delay)
            and float(r["sigma"]) == 0.0]  # fmt: skip
    return np.mean(np.asarray(rows, dtype=float), axis=0) if rows else None


def reading_plain(ci) -> str:
    if ci is None:
        return "no interval"
    return "the plain view admits a policy that fails less than the plain learners" if ci[0] > 0 else "not separated at n = 10"


def reading_full(ci) -> str:
    if ci is None:
        return "no interval"
    if ci[0] > 0:
        return "a plain-expressible policy fails less than the full-view learners"
    if ci[1] < 0:
        return "the full-view learners beat this plain-expressible reference"
    return "not separated at n = 10"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", choices=("dev",), required=True, help="dev episodes only")
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "value_of_coupling")
    args = parser.parse_args()

    reports = {p: json.loads(p.read_text()) for p in args.reports}
    first = next(iter(reports.values()))
    sizes, episodes = tuple(first["args"]["class_sizes"]), int(first["args"]["episodes"])
    tier = load_tiers(ROOT / "seeds.yaml")["dev"]
    for path, report in reports.items():
        if tuple(report["args"]["class_sizes"]) != sizes or report["evaluation_episode_seeds"] != first["evaluation_episode_seeds"]:
            parser.error(f"{path} has other episodes or another instance than {args.reports[0]}")
    if first["evaluation_episode_seeds"] != [tier.start + e + 10_000 for e in range(episodes)]:
        parser.error("the reports' evaluation episodes are not the dev tier's first ones")

    jobs = [((lam, delay), kind, episodes, tier.start, sizes) for kind in (P_STAR, FRESH, "greedy") for lam, delay in CELLS]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(evaluate, jobs))
    rates = {(r["cell"], r["policy"]): np.asarray(r["expected_failure_rate"]) for r in results}

    lines = ["Plain-view-expressible memoryless planner against the arm-2 learners (addendum 6, "
             "decisions/2026-12-07-value-of-coupling.md); dev diagnostic, not a result",
             f"script sha256 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}"]
    lines += [f"{p.as_posix()} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()} set {r['args'].get('set')}" for p, r in reports.items()]
    out = {"addendum": 6, "reports": [p.as_posix() for p in reports], "cells": {}}
    reproduced = True
    for lam, delay in CELLS:
        cell = f"{lam}:{delay}"
        logged = np.asarray(first["baselines"]["0.0"][cell]["greedy"]["expected_failure_rate"])
        same = bool(np.array_equal(logged, rates[(cell, "greedy")]))
        reproduced &= same
        refs = {k: float(np.mean(v["expected_failure_rate"])) for k, v in first["baselines"]["0.0"][cell].items()}
        lines.append(f"cell {cell}: P* {rates[(cell, P_STAR)].mean():.4f}, {FRESH} (mixing) {rates[(cell, FRESH)].mean():.4f}; "
                     f"report references " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(refs.items()))
                     + f"; greedy reproduced exactly: {same}")  # fmt: skip
        out["cells"][cell] = {"p_star": rates[(cell, P_STAR)].tolist(), "fresh_mixing": rates[(cell, FRESH)].tolist(),
                              "greedy_reproduced": same, "rows": []}  # fmt: skip
        for path, report in reports.items():
            alpha = dict(kv.split("=") for kv in report["args"].get("set", []) if "=" in kv).get("alpha")
            for variant in ("oc-sac", "sac"):
                read = alpha is not None and float(alpha) == READ[variant] and cell != "0.0:0"
                row = {"report": path.as_posix(), "alpha": alpha, "variant": variant, "read": read}
                for view, key, rule in (("plain-mdp", "g_plain", reading_plain), ("full", "g_full", reading_full)):
                    learner = learner_by_episode(report, view, variant, cell)
                    if learner is None:
                        continue
                    g = learner - rates[(cell, P_STAR)]
                    ci = t_ci95(g)
                    row[key] = {"mean": float(g.mean()), "ci95": ci, "learner_mean": float(learner.mean()), "reading": rule(ci)}
                out["cells"][cell]["rows"].append(row)
                if "g_plain" in row and "g_full" in row:
                    tag = "READ" if read else "descriptive"
                    lines.append(f"  [{tag}] {variant} alpha {alpha}: plain {row['g_plain']['learner_mean']:.4f}, full "
                                 f"{row['g_full']['learner_mean']:.4f}; g_plain {row['g_plain']['mean']:+.4f} "
                                 f"[{row['g_plain']['ci95'][0]:+.4f}, {row['g_plain']['ci95'][1]:+.4f}] -> {row['g_plain']['reading']}; "
                                 f"g_full {row['g_full']['mean']:+.4f} [{row['g_full']['ci95'][0]:+.4f}, {row['g_full']['ci95'][1]:+.4f}] "
                                 f"-> {row['g_full']['reading']}")  # fmt: skip
    lines.append(f"episodes reproduced (greedy, every cell): {reproduced}" + ("" if reproduced else "; NOTHING ABOVE IS READ"))
    out["episodes_reproduced"] = reproduced

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    for suffix, body in ((".txt", text), (".json", json.dumps(out, indent=2))):
        with open(args.out / f"plain_expressible_{stamp}{suffix}", "x", encoding="utf-8", newline="\n") as fh:  # "x": never overwrite
            fh.write(body)
    print(text, end="")
    print(f"written {args.out / f'plain_expressible_{stamp}.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
