"""The value of modelling the occupancy coupling, planners only: the aware replanner against the memoryless replanner.

    .venv/bin/python experiments/sweep_value_of_coupling.py --tier dev --workers 4

The aware replanner is the repository's planner on the true mean-field model, replanning every quarter
(train_agent.REPLANNER). The memoryless replanner (experiments/plain_mdp.py) is the same planner with every setting
equal, given a memoryless model of the same instance: the occupancy replaced by this quarter's share (lam = 0, delay
= 0) in the model it plans on, while both are executed and evaluated on the true kernel. The calibrated memoryless
replanner plans on the memoryless law fitted to the cell's true kernel (plain_mdp.calibrate) on 20 dev episodes
disjoint from the evaluation ones, eval_seed(50..69); a cell whose fit fails records why and runs no planner. The
delay-aware replanners plan with lam = 0 but the cell's delay and pending quarters: uncalibrated, the repository's
oracle at lam = 0; calibrated, the affine law fitted at lag = delay on the same calibration episodes
(plain_mdp.DelayAwareReplanner). The model-learning replanner (learned_model.py) fits kappa, delta, lam and the delay
to the same calibration episodes and plans on the fitted model, recording its fits on subsets of those episodes for the
identifiability check. The one-step myopic greedy heuristic, the tuned rotation and uniform mixing are
evaluated beside them as references.
--groups runs a subset; a launch without the aware replanner, the memoryless replanner and the references is not
summarised here and is read with experiments/read_value_of_coupling.py beside a launch that has them.

Grid (decisions/2026-12-07-value-of-coupling.md, fixed before any cell ran): class sizes (2, 2) and (8, 5, 4, 2, 1),
lam in {0, 0.5, 0.8, 0.9} by delay in {0, 1, 3}, resistance noise 0 and 0.2, every other parameter at line B's
values (train_agent.make_env). Every policy in every cell meets the same dev evaluation episodes. At lam = 0, delay =
0 (the control) the two planners run the same computation, so their difference must be exactly zero on every episode;
anything else is a bug and the script exits 1.

Per cell: d = memoryless minus aware, paired by episode, with its 95% t-interval, IQM, P(aware fails less) over all
pairs, episodes where the aware replanner fails less, and the reading "larger", "smaller" or "no evidence". Per
instance and noise level, d's growth along lam (each delay) and along delay (each lam), contrasts paired by episode,
each row or column read "grows", "shrinks", "non-monotone" or "no evidence". Writes a JSON report with every
per-episode value and a text reading to runs/value_of_coupling/; nothing there is rewritten.
"""

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np

from learned_model import LEARNER, LearnedModelReplanner, learn
from plain_mdp import (CALIBRATED_DELAY_AWARE_REPLANNER, CALIBRATED_REPLANNER, DELAY_AWARE_REPLANNER, MEMORYLESS_REPLANNER, DelayAwareReplanner,
                       MemorylessReplanner, calibrate)  # fmt: skip
from train_agent import JOB_THREADS, REPLANNER, ROOT, _episode_stats, git_state, iqm, load_tiers, make_env, probability_of_improvement

INSTANCES = ((2, 2), (8, 5, 4, 2, 1))
LAMS = (0.0, 0.5, 0.8, 0.9)
DELAYS = (0, 1, 3)
SIGMAS = (0.0, 0.2)
EPISODES = 20
CONTROL = (0.0, 0)  # lam, delay: the coupling carries nothing, and the two planners coincide
AWARE = "aware replanner"
REFERENCES = ("greedy", "tuned rotation", "uniform")
GROUPS = (AWARE, MEMORYLESS_REPLANNER, CALIBRATED_REPLANNER, DELAY_AWARE_REPLANNER, CALIBRATED_DELAY_AWARE_REPLANNER, LEARNER, "references")  # one job each per cell
SUMMARISED = (AWARE, MEMORYLESS_REPLANNER, "references")  # the groups this script's own summary needs
CALIBRATION_OFFSET = 50  # calibration episodes start this many dev episodes in, past every evaluation episode
CALIBRATION_EPISODES = 20
CHECK = {True: "passed", False: "FAILED", None: "no control cell in this launch"}


def policies(group: str, env) -> list[tuple[str, object]]:
    """(label, policy) for each policy of one job group, every policy bound to `env`."""
    from ocmdp.baselines.heuristics import MyopicGreedy, uniform_mixing
    from ocmdp.baselines.oracle import FullInformationOracle, tuned_cycling

    if group == AWARE:
        return [(AWARE, FullInformationOracle(env, replan_every=1, name=AWARE))]
    if group == MEMORYLESS_REPLANNER:
        return [(MEMORYLESS_REPLANNER, MemorylessReplanner(env))]
    if group == DELAY_AWARE_REPLANNER:
        return [(DELAY_AWARE_REPLANNER, FullInformationOracle(env, lam=0.0, replan_every=1, name=DELAY_AWARE_REPLANNER))]
    if group == "references":
        return [("greedy", MyopicGreedy()), ("tuned rotation", tuned_cycling(env.unwrapped.config)), ("uniform", uniform_mixing(env.action_space.n))]
    raise ValueError(f"unknown group {group!r}")


def evaluate_group(job: tuple) -> dict:
    """One (instance, lam, delay, noise, group): every policy of the group on the same episodes, per-episode values kept."""
    import torch

    from ocmdp.agents.oc_sac import SACConfig
    from ocmdp.eval.rollout import rollout
    from ocmdp.eval.seeds import eval_seed

    sizes, lam, delay, sigma, group, episodes, first_episode = job
    torch.set_num_threads(JOB_THREADS)
    env = make_env(sigma, sizes, delay=delay, lam=lam)
    gamma = SACConfig().gamma
    out, extra = {}, {}
    if group == CALIBRATED_REPLANNER:
        extra["calibration"] = fit = calibrate(env, CALIBRATION_EPISODES, first_episode + CALIBRATION_OFFSET)
        chosen = [] if fit["failed"] else [(CALIBRATED_REPLANNER, MemorylessReplanner(env, name=CALIBRATED_REPLANNER, law=fit))]
    elif group == CALIBRATED_DELAY_AWARE_REPLANNER:
        extra["calibration"] = fit = calibrate(env, CALIBRATION_EPISODES, first_episode + CALIBRATION_OFFSET, lag=delay)
        chosen = [] if fit["failed"] else [(CALIBRATED_DELAY_AWARE_REPLANNER, DelayAwareReplanner(env, law=fit))]
    elif group == LEARNER:
        extra["learned"] = learned = learn(env, CALIBRATION_EPISODES, first_episode + CALIBRATION_OFFSET)
        chosen = [] if learned["fit"]["failed"] else [(LEARNER, LearnedModelReplanner(env, learned["fit"]))]
    else:
        chosen = policies(group, env)
    for label, policy in chosen:
        start, logs, predicted = time.time(), [], []
        for e in range(episodes):
            logs.append(rollout(env, policy, eval_seed(first_episode + e)))
            predicted.append(getattr(policy, "predicted_failure_rate", None))  # a planner's own-model forecast, made at quarter 0
        out[label] = {"name": policy.name, **_episode_stats(env, logs, gamma), "seconds": time.time() - start}
        if any(p is not None for p in predicted):
            out[label]["predicted_failure_rate"] = predicted
    return {"cell": [list(sizes), lam, delay, sigma], "group": group, "policies": out, **extra}


def interval(values) -> dict:
    """Mean and 95% t-interval of `values`; with zero spread the interval is the mean itself."""
    from ocmdp.eval.vv import aggregate

    agg = aggregate(values)
    half = agg["ci95"] or 0.0
    return {"mean": agg["mean"], "ci95": [agg["mean"] - half, agg["mean"] + half], "n": len(values)}


def reading(ci: list[float]) -> str:
    """'larger' if the interval lies above zero, 'smaller' if below, 'no evidence' if it contains zero."""
    return "larger" if ci[0] > 0 else "smaller" if ci[1] < 0 else "no evidence"


def summarise_cell(rates: dict[str, np.ndarray]) -> dict:
    """The memoryless-minus-aware gap of one cell, paired by episode, with the references against the aware replanner."""
    aware, memoryless, uniform = rates[AWARE], rates[MEMORYLESS_REPLANNER], rates["uniform"]
    d = memoryless - aware
    gap = interval(d)
    out = {
        "policies": {name: interval(r) for name, r in rates.items()},
        "memoryless minus aware": {
            **gap, "iqm": iqm(d), "reading": reading(gap["ci95"]),
            "probability_aware_fails_less": probability_of_improvement(aware, memoryless),
            "episodes_where_aware_fails_less": int(np.sum(d > 0)), "episodes_tied": int(np.sum(d == 0)),
        },
        "memoryless share of the aware gain over uniform": interval((uniform - memoryless) / (uniform - aware)),
    }  # fmt: skip
    for name in REFERENCES[:2]:
        ref = interval(rates[name] - aware)
        out[f"{name} minus aware"] = {**ref, "reading": reading(ref["ci95"])}
    return out


def trend(differences: list[tuple[str, np.ndarray]]) -> dict:
    """Contrasts along one row or column of the grid, paired by episode, and the row's verdict.

    `differences` is the ordered list of (label, per-episode d). Adjacent contrasts and the end-to-end contrast each
    get a 95% t-interval and a reading. Verdict: "grows" if end to end reads larger and no adjacent contrast reads
    smaller; "shrinks" if end to end reads smaller and none reads larger; "non-monotone" if at least one adjacent
    contrast reads larger and at least one smaller; "no evidence" otherwise.
    """
    def contrast(a, b):
        ci = interval(b[1] - a[1])
        return {"from": a[0], "to": b[0], **ci, "reading": reading(ci["ci95"])}

    adjacent = [contrast(a, b) for a, b in zip(differences, differences[1:])]
    end = contrast(differences[0], differences[-1])
    readings = {c["reading"] for c in adjacent}
    if "larger" in readings and "smaller" in readings:
        verdict = "non-monotone"
    elif end["reading"] == "larger" and "smaller" not in readings:
        verdict = "grows"
    elif end["reading"] == "smaller" and "larger" not in readings:
        verdict = "shrinks"
    else:
        verdict = "no evidence"
    return {"adjacent": adjacent, "end_to_end": end, "verdict": verdict}


def growth(d: dict[tuple[float, int], np.ndarray], lams: tuple, delays: tuple) -> dict:
    """Growth of d along lam for each delay and along delay for each lam, for one instance and noise level."""
    along_lam = {str(delay): trend([(f"lam {lam}", d[(lam, delay)]) for lam in lams]) for delay in delays}
    along_delay = {str(lam): trend([(f"delay {delay}", d[(lam, delay)]) for delay in delays]) for lam in lams}
    return {
        "along_lam_by_delay": along_lam,
        "along_delay_by_lam": along_delay,
        "grows_with_lam": all(t["verdict"] == "grows" for t in along_lam.values()),
        "grows_with_delay": all(t["verdict"] == "grows" for t in along_delay.values()),
    }


def _fmt(ci: list[float]) -> str:
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def text_reading(report: dict) -> str:
    """The reading as text: per instance and noise level, every cell's gap with the control's beside it, then growth."""
    lines = [f"{report['launch_id']}  dev tier, {report['episodes']} episodes per cell, planners only (nothing trained; runs learned: not applicable)",
             f"control check (d exactly 0 at lam 0, delay 0 on every episode): {CHECK[report['control_check']['passed']]}"]  # fmt: skip
    counts: dict[str, int] = {}
    for key, block in report["summary"].items():
        control = block["cells"].get(f"{CONTROL[0]}|{CONTROL[1]}")
        control_text = f"control d {control['memoryless minus aware']['mean']:+.4f}" if control else "control not in this launch"
        lines.append(f"\n{key}  ({control_text})")
        lines.append("  lam  delay   aware    memoryless  d = memoryless - aware [95% t]   IQM d     P(aware less)  aware less  reading      greedy-aware  rotation-aware")
        for cell, s in block["cells"].items():
            lam, delay = cell.split("|")
            g = s["memoryless minus aware"]
            counts[g["reading"]] = counts.get(g["reading"], 0) + 1
            lines.append(
                f"  {lam:4} {delay:>5}   {s['policies'][AWARE]['mean']:.4f}   {s['policies'][MEMORYLESS_REPLANNER]['mean']:.4f}"
                f"      {g['mean']:+.4f} {_fmt(g['ci95'])}   {g['iqm']:+.4f}   {g['probability_aware_fails_less']:.2f}"
                f"          {g['episodes_where_aware_fails_less']:2}/{g['n']}      {g['reading']:12} {s['greedy minus aware']['mean']:+.4f}"
                f"       {s['tuned rotation minus aware']['mean']:+.4f}"
            )
        if "growth" in block:
            gr = block["growth"]
            for axis, rows in (("along lam, delay", gr["along_lam_by_delay"]), ("along delay, lam", gr["along_delay_by_lam"])):
                for fixed, t in rows.items():
                    steps = "; ".join(f"{c['from']}->{c['to']} {c['mean']:+.4f} {_fmt(c['ci95'])} {c['reading']}" for c in t["adjacent"])
                    e = t["end_to_end"]
                    lines.append(f"  {axis} {fixed}: {t['verdict']}  (end to end {e['mean']:+.4f} {_fmt(e['ci95'])} {e['reading']}; {steps})")
            lines.append(f"  grows with lam: {gr['grows_with_lam']}; grows with delay: {gr['grows_with_delay']}")
    lines.append("\ncell readings across the launch: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return "\n".join(lines) + "\n"


def summarise(results: list[dict], instances, lams, delays, sigmas) -> tuple[dict, dict]:
    """Per instance and noise level: every cell's summary and, when the grid has at least two values per axis, growth."""
    by_cell: dict[tuple, dict[str, np.ndarray]] = {}
    for r in results:
        sizes, lam, delay, sigma = r["cell"]
        for name, stats in r["policies"].items():
            by_cell.setdefault((tuple(sizes), lam, delay, sigma), {})[name] = np.asarray(stats["expected_failure_rate"])
    summary, control = {}, {"passed": None, "max_abs_d": None, "cells": 0}  # None until a control cell is read
    for sizes in instances:
        for sigma in sigmas:
            cells, d = {}, {}
            for lam in lams:
                for delay in delays:
                    rates = by_cell[(sizes, lam, delay, sigma)]
                    cells[f"{lam}|{delay}"] = summarise_cell(rates)
                    d[(lam, delay)] = rates[MEMORYLESS_REPLANNER] - rates[AWARE]
                    if (lam, delay) == CONTROL:
                        control["cells"] += 1
                        control["max_abs_d"] = max(control["max_abs_d"] or 0.0, float(np.abs(d[(lam, delay)]).max()))
                        control["passed"] = control["passed"] is not False and bool(np.all(d[(lam, delay)] == 0.0))
            block = {"cells": cells}
            if len(lams) > 1 and len(delays) > 1:
                block["growth"] = growth(d, lams, delays)
            summary[f"class sizes {list(sizes)}, noise {sigma}"] = block
    return summary, control


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=("dev",), required=True, help="dev only: a diagnostic")
    parser.add_argument("--episodes", type=int, default=EPISODES, help="dev evaluation episodes per cell, the same in every cell")
    parser.add_argument("--instances", nargs="+", default=[",".join(map(str, s)) for s in INSTANCES], metavar="N,N,...",
                        help="class sizes of each instance, comma separated")  # fmt: skip
    parser.add_argument("--lams", type=float, nargs="+", default=list(LAMS))
    parser.add_argument("--delays", type=int, nargs="+", default=list(DELAYS))
    parser.add_argument("--sigmas", type=float, nargs="+", default=list(SIGMAS))
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS), help="the job groups to run in every cell")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("runs/value_of_coupling"))
    args = parser.parse_args()
    tier = load_tiers(ROOT / "seeds.yaml")["dev"]
    if {CALIBRATED_REPLANNER, CALIBRATED_DELAY_AWARE_REPLANNER, LEARNER} & set(args.groups) and args.episodes > CALIBRATION_OFFSET:
        parser.error(f"--episodes above {CALIBRATION_OFFSET} would overlap the calibration episodes")
    if not 2 <= args.episodes <= len(tier):
        parser.error(f"--episodes must lie in [2, {len(tier)}]: an interval needs two episodes, and episodes come from the dev tier")
    try:
        instances = [tuple(int(n) for n in s.split(",")) for s in args.instances]
    except ValueError:
        parser.error("--instances takes comma-separated class sizes, e.g. 2,2 8,5,4,2,1")
    if any(len(s) < 2 or min(s) < 1 for s in instances):
        parser.error("each instance needs at least two classes of at least one drug each")
    if any(not 0.0 <= lam < 1.0 for lam in args.lams) or min(args.delays) < 0:
        parser.error("lam must lie in [0, 1) and delay must be non-negative")
    if args.out.exists() and not args.out.is_dir():
        parser.error(f"--out {args.out} exists and is not a directory")
    args.out.mkdir(parents=True, exist_ok=True)
    lams, delays, sigmas = tuple(args.lams), tuple(args.delays), tuple(args.sigmas)
    git = git_state()
    launch_id = f"planner_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    jobs = [(sizes, lam, delay, sigma, group, args.episodes, tier.start)
            for group in GROUPS if group in args.groups for sizes in instances for lam in lams for delay in delays for sigma in sigmas]  # fmt: skip
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    results, errors = [], []
    with ProcessPoolExecutor(args.workers) as pool:  # the replanner jobs come first in `jobs`, so the long ones start first
        futures = {pool.submit(evaluate_group, job): job for job in jobs}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:  # recorded, so the jobs that finished are kept and the report is still written
                errors.append({"job": list(futures[future][:5]), "error": repr(exc)})
    results.sort(key=lambda r: (GROUPS.index(r["group"]), r["cell"]))
    summarised = not errors and all(group in args.groups for group in SUMMARISED)
    summary, control = summarise(results, instances, lams, delays, sigmas) if summarised else ({}, {"passed": None, "max_abs_d": None, "cells": 0})
    report = {
        "launch_id": launch_id, "tier": "dev", "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "args": {k: (v.as_posix() if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "git": git, "git_at_finish": git_state(),
        "backend": {"name": "local", "platform": platform.platform(), "workers": args.workers,
                    "packages": {name: version(name) for name in ("numpy", "torch", "gymnasium")}},
        "episodes": args.episodes, "evaluation_episode_seeds": [tier.start + e + 10_000 for e in range(args.episodes)],
        "planners": {AWARE: f"FullInformationOracle(env, replan_every=1), the true model ({REPLANNER} in train_agent)",
                     MEMORYLESS_REPLANNER: "plain_mdp.MemorylessReplanner(env): the same, planning on lam = 0, delay = 0",
                     CALIBRATED_REPLANNER: "plain_mdp.MemorylessReplanner(env, law=calibrate(...)): the affine memoryless law fitted at lag 0",
                     DELAY_AWARE_REPLANNER: "FullInformationOracle(env, lam=0.0, replan_every=1): lam = 0 with the true delay and pending",
                     CALIBRATED_DELAY_AWARE_REPLANNER: "plain_mdp.DelayAwareReplanner(env, law=calibrate(..., lag=delay))",
                     LEARNER: "learned_model.LearnedModelReplanner(env, learn(...)['fit']): kappa, delta, lam and delay fitted"},
        "control": {"lam": CONTROL[0], "delay": CONTROL[1]},
        "control_check": control,
        "errors": errors,
        "results": results,
        "summary": summary,
    }  # fmt: skip
    if not summarised and not errors:
        report["not_summarised"] = f"this launch runs {args.groups}; read it with experiments/read_value_of_coupling.py beside a launch with {list(SUMMARISED)}"
    path = args.out / f"{launch_id}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    if not summarised and not errors:
        print(f"{report['not_summarised']}\nReport: {path}")
        return 0
    if errors:
        print(f"{len(errors)} jobs failed; the report keeps the {len(results)} that finished and is not summarised:\n  "
              + "\n  ".join(f"{e['job']}: {e['error']}" for e in errors), file=sys.stderr)  # fmt: skip
        return 1
    text = text_reading(report)
    (args.out / f"{launch_id}.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"Report: {path}")
    if control["passed"] is False:
        print(f"STOP: the two planners differ at the control (max |d| {control['max_abs_d']:.3e}); this is a bug, read no other cell", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
