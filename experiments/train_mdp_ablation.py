"""The value of modelling the occupancy coupling, learned agents: each agent on the full OC-MDP observation against the
identical agent on the plain-MDP view, on paired seeds. A dev diagnostic.

    .venv/bin/python experiments/train_mdp_ablation.py --tier dev --condition c-given --sigmas 0.0 \\
        --seeds 0 1 2 3 4 5 6 7 8 9 --set temperature=fixed --set-oc-sac alpha=0.03 --set-sac alpha=0.1 --workers 4

The full view is the method's observation (train_agent.make_env, which asserts the pending occupancy). The plain-MDP
view (plain_mdp.PlainMDPView) zeroes the visible occupancy, this quarter's counts and the pending occupancy, leaving
resistance and the elapsed fraction: a labelled comparator, not the method. Training, evaluation and statistics are
train_agent's, imported unchanged; the agents are ocmdp.agents.oc_sac's OC-SAC and SAC (train_agent.VARIANTS), set
per agent with --set, --set-oc-sac and --set-sac exactly as train_agent.py takes them.

--views adds "plain-mdp-native" (plain_mdp.PlainMDPView with native=True): the same information with the zeroed
inputs removed, so its first layer is narrower and its initial weights differ; it is a sensitivity check of the zeroed
view, read against both the full and the zeroed view.

Cells are LAM:DELAY pairs on one instance (--class-sizes, default (8, 5, 4, 2, 1)); the defaults are line B's (0.8:1),
a longer memory and delay (0.9:3) and the control (0:0), where the next transition depends on resistance and the
current drug only, so the plain view loses no Markov information. Both views of an agent and seed train in one
process, one after the other, so they share the initial weights (the initial parameter hash is checked), the training
reset sequence, the replay sampling stream and the evaluation episodes; a pair that breaks any of these is a pairing
defect and the launch exits 1.

Per cell, noise level and agent: each view's failure rate with its 95% t-interval, IQM, runs learned (more than half
the aware replanner's gain over uniform on the same episodes, a diverged run counted as not learned) and diverged
runs; then d = plain minus full, paired by seed, with its 95% t-interval, IQM, P(full fails less) over all pairs,
seeds where full fails less, the same d under argmax evaluation, and the reading "larger", "smaller" or "no evidence".
Between consecutive cells in (lam, delay) order, the Welch 95% interval of the change in d: seeds are not paired
across cells, since the observation's width changes with the delay and so do the initial weights. Uniform, the aware
replanner, the memoryless replanner and the myopic greedy heuristic are evaluated on the same episodes as references.

Settings under which training reads occupancy past the observation (--set entropy_of=occupancy, state_entropy > 0)
are refused. Writes to --out (default runs/value_of_coupling/): the runs and references as <launch id>.raw.json
before anything is summarised, then the full report <launch id>.json (a noise level whose summary fails is recorded
as "not_summarised" with the error), a text reading and the final checkpoints.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from plain_mdp import MemorylessReplanner, PlainMDPView
from stats import t_quantile
from train_agent import (CONDITIONS, DEFAULT_SEEDS, JOB_THREADS, REPLANNER, ROOT, VARIANTS, _episode_stats, _parse_overrides, _policy_entropy,
                         _rollouts, git_state, host, imbalance_kl, iqm, load_tiers, make_env, pin_interop_threads, platform_fields,
                         probability_of_improvement, variant_overrides)  # fmt: skip

VIEWS = ("full", "plain-mdp", "plain-mdp-native")
DEFAULT_VIEWS = ("full", "plain-mdp")
VIEW_DESCRIPTIONS = {
    "full": "the method's observation (train_agent.make_env, pending occupancy asserted)",
    "plain-mdp": "plain_mdp.PlainMDPView: occupancy, this quarter's counts and pending occupancy zeroed; resistance and elapsed fraction kept",
    "plain-mdp-native": "plain_mdp.PlainMDPView(native=True): only resistance and elapsed fraction, a narrower first layer",
}
# (view, minus view, summary key, Welch key) for every contrast whose two views a launch ran
CONTRASTS = (
    ("plain-mdp", "full", "plain minus full (paired by seed)", "change of the gap between cells (Welch)"),
    ("plain-mdp-native", "full", "plain-mdp-native minus full (paired by seed)", "change of the native gap between cells (Welch)"),
    ("plain-mdp-native", "plain-mdp", "plain-mdp-native minus plain-mdp (paired by seed)", None),
)
CELLS = ("0.8:1", "0.9:3", "0:0")  # line B's defaults, a longer memory and delay, the control
CLASS_SIZES = (8, 5, 4, 2, 1)
# settings under which oc_sac.train reads occupancy past the observation: the occupancy form of the entropy reads the
# simulator's own occupancy and pending quarters, and the state-entropy reward reads the occupancy features, which the
# view has zeroed; either would make the two views differ by more than what each agent observes
LEAKS = {"entropy_of": lambda value: value != "policy", "state_entropy": lambda value: value > 0}
_views_in_process = 0  # view runs this worker process has started, recorded so the pairing can be checked


def parse_cell(text: str) -> tuple[float, int]:
    lam, sep, delay = text.partition(":")
    if not sep:
        raise ValueError(f"a cell is LAM:DELAY, got {text!r}")
    lam_value, delay_value = float(lam), int(delay)
    if not 0.0 <= lam_value < 1.0 or delay_value < 0:
        raise ValueError(f"lam must lie in [0, 1) and delay be non-negative, got {text!r}")
    return lam_value, delay_value


def view_env(view: str, sigma: float, sizes: tuple, lam: float, delay: int, condition: str):
    """The method's environment, which make_env checks carries the pending occupancy, seen through `view`."""
    env = make_env(sigma, sizes, delay=delay, lam=lam, condition=condition)
    if view == "full":
        return env
    if view == "plain-mdp":
        return PlainMDPView(env)
    if view == "plain-mdp-native":
        return PlainMDPView(env, native=True)
    raise ValueError(f"view must be one of {VIEWS}, got {view!r}")


def train_view(view: str, variant: str, cell: tuple[float, int], sigma: float, seed: int, quarters: int, episodes: int, overrides: dict,
               first_episode: int, sizes: tuple, condition: str) -> dict:  # fmt: skip
    """One agent on one view, trained and evaluated as train_agent and train_comparators do."""
    import torch

    from ocmdp.agents.oc_sac import QuarterlyChoicePolicy, SACConfig, checkpoint_bytes, parameter_sha256, train

    global _views_in_process
    _views_in_process += 1
    torch.set_num_threads(JOB_THREADS)
    lam, delay = cell
    env = view_env(view, sigma, sizes, lam, delay, condition)
    cfg = SACConfig(**{"total_quarters": quarters, **overrides, **VARIANTS[variant], "drug_embedding": CONDITIONS[condition]})
    record = {"view": view, "variant": variant, "lam": lam, "delay": delay, "sigma": sigma, "seed": seed, "host": host(_views_in_process)}
    start = time.time()
    try:
        result = train(env, cfg, seed)
    except FloatingPointError as exc:
        return {**record, "diverged": str(exc), "diverged_at_decision": exc.decisions}
    agent = result.agent
    observations = []

    def choose(obs, rng):
        observations.append(np.array(obs, dtype=np.float32))
        return agent.choose(obs, rng)

    policy = QuarterlyChoicePolicy(choose, env.action_space.n, variant)
    argmax = QuarterlyChoicePolicy(lambda obs, rng: agent.choose(obs, rng, greedy=True), env.action_space.n, variant)
    logs = _rollouts(env, policy, episodes, first_episode)
    classes = env.unwrapped.coupling.identical_row_classes()
    return {
        **record, "seconds": time.time() - start,
        "parameter_sha256": {**result.parameter_sha256, "final": parameter_sha256(agent)},
        "learning_curve": [float(np.mean(result.episode_failure[i : i + 25])) for i in range(0, len(result.episode_failure), 25)],
        **_episode_stats(env, logs, cfg.gamma),
        "policy_entropy": _policy_entropy(np.stack([agent.probs(obs) for obs in np.stack(observations)]), classes),
        "alpha_at_evaluation": float(agent.temperature()),
        "entropy_range": {"floor": agent.entropy_floor, "maximum": agent.entropy_max, "target": agent.entropy_target},
        "argmax": _episode_stats(env, _rollouts(env, argmax, episodes, first_episode), cfg.gamma),
        "checkpoints": [(cfg.total_quarters, checkpoint_bytes(agent, cfg.total_quarters))],
    }  # fmt: skip


def train_views(job: tuple) -> list[dict]:
    """Every view of one (cell, noise level, agent, seed), one after the other in this process."""
    pin_interop_threads()
    cell, sigma, variant, seed, quarters, episodes, overrides, first_episode, sizes, condition, views = job
    return [train_view(view, variant, cell, sigma, seed, quarters, episodes, overrides, first_episode, sizes, condition) for view in views]


def evaluate_references(job: tuple) -> dict:
    """Uniform, the aware and memoryless replanners and myopic greedy on one cell's evaluation episodes."""
    import torch

    from ocmdp.baselines.heuristics import MyopicGreedy, uniform_mixing
    from ocmdp.baselines.oracle import FullInformationOracle

    cell, sigma, episodes, first_episode, sizes, gamma = job
    torch.set_num_threads(JOB_THREADS)
    lam, delay = cell
    env = make_env(sigma, sizes, delay=delay, lam=lam)
    references = [uniform_mixing(env.action_space.n), MyopicGreedy(), FullInformationOracle(env, replan_every=1, name=REPLANNER), MemorylessReplanner(env)]
    return {"lam": lam, "delay": delay, "sigma": sigma,
            "baselines": {p.name: _episode_stats(env, _rollouts(env, p, episodes, first_episode), gamma) for p in references}}  # fmt: skip


def t_ci95(values) -> list[float] | None:
    from ocmdp.eval.vv import aggregate

    if len(values) < 2:
        return None
    agg = aggregate(values)
    return [agg["mean"] - agg["ci95"], agg["mean"] + agg["ci95"]]


def welch_ci95(a, b) -> list[float] | None:
    """95% Welch interval of mean(b) - mean(a), unpaired; None without two values on each side or with no spread at all."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        return None
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    if va + vb == 0:
        return None
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    half = t_quantile(0.975, df) * math.sqrt(va + vb)
    diff = float(b.mean() - a.mean())
    return [diff - half, diff + half]


def reading(ci: list[float] | None) -> str:
    if ci is None:
        return "no interval"
    return "larger" if ci[0] > 0 else "smaller" if ci[1] < 0 else "no evidence"


def cell_key(lam: float, delay: int) -> str:
    return f"{lam}:{delay}"


def summarise(runs: list[dict], baselines: dict, cells: list[tuple[float, int]], sigma: float, views: tuple[str, ...] = DEFAULT_VIEWS) -> dict:
    """Per agent and cell: every view, and each CONTRASTS gap whose views ran, paired by seed; then the Welch change of
    each gap against the full view between consecutive cells."""
    contrasts = [c for c in CONTRASTS if c[0] in views and c[1] in views]
    out = {}
    for variant in VARIANTS:
        per_cell, gaps = {}, {c[2]: {} for c in contrasts}
        for cell in cells:
            lam, delay = cell
            base = baselines[cell_key(lam, delay)]
            uniform = float(np.mean(base["uniform"]["expected_failure_rate"]))
            replanner = float(np.mean(base[REPLANNER]["expected_failure_rate"]))
            rows, per_seed, per_seed_argmax = {}, {}, {}
            for view in views:
                mine = [r for r in runs if (r["variant"], r["view"], r["lam"], r["delay"], r["sigma"]) == (variant, view, lam, delay, sigma)]
                done = [r for r in mine if "diverged" not in r]
                per_seed[view] = {r["seed"]: float(np.mean(r["expected_failure_rate"])) for r in done}
                per_seed_argmax[view] = {r["seed"]: float(np.mean(r["argmax"]["expected_failure_rate"])) for r in done}
                rates = np.array(list(per_seed[view].values()))
                rows[view] = {
                    "mean": float(rates.mean()) if rates.size else None, "ci95": t_ci95(rates), "iqm": iqm(rates) if rates.size else None,
                    "runs_learned": int(np.sum((uniform - rates) / (uniform - replanner) > 0.5)), "runs": len(mine), "diverged": len(mine) - len(done),
                    "argmax_mean": float(np.mean(list(per_seed_argmax[view].values()))) if done else None,
                    "policy_entropy": {k: float(np.mean([r["policy_entropy"][k] for r in done])) for k in ("action", "within_class")} if done else None,
                    "alpha_at_evaluation": float(np.mean([r["alpha_at_evaluation"] for r in done])) if done else None,
                }  # fmt: skip
            entry = {**rows, "references": {name: float(np.mean(b["expected_failure_rate"])) for name, b in base.items()}}
            for view, other, key, _ in contrasts:
                shared = sorted(set(per_seed[other]) & set(per_seed[view]))
                d = np.array([per_seed[view][s] - per_seed[other][s] for s in shared])
                d_argmax = np.array([per_seed_argmax[view][s] - per_seed_argmax[other][s] for s in shared])
                gaps[key][cell] = d
                ci = t_ci95(d)
                entry[key] = {
                    "mean": float(d.mean()) if d.size else None, "ci95": ci, "iqm": iqm(d) if d.size else None, "n": int(d.size), "seeds": shared,
                    "reading": reading(ci),
                    f"probability_{other}_fails_less": probability_of_improvement([per_seed[other][s] for s in shared], [per_seed[view][s] for s in shared]) if shared else None,
                    f"seeds_where_{other}_fails_less": int(np.sum(d > 0)),
                    "argmax": {"mean": float(d_argmax.mean()) if d.size else None, "ci95": t_ci95(d_argmax), "reading": reading(t_ci95(d_argmax))},
                }  # fmt: skip
            per_cell[cell_key(lam, delay)] = entry
        out[variant] = {"cells": per_cell}
        ordered = sorted(cells)
        for _, _, key, welch_key in contrasts:
            if welch_key is None:
                continue
            changes = {}
            for a, b in zip(ordered, ordered[1:]):
                ci = welch_ci95(gaps[key][a], gaps[key][b])
                changes[f"{cell_key(*b)} minus {cell_key(*a)}"] = {
                    "mean": float(gaps[key][b].mean() - gaps[key][a].mean()) if gaps[key][a].size and gaps[key][b].size else None,
                    "ci95": ci, "reading": reading(ci)}  # fmt: skip
            out[variant][welch_key] = changes
    return out


def summaries(runs: list[dict], baselines: dict, cells: list[tuple[float, int]], sigmas: list[float], errors: list[dict],
              views: tuple[str, ...] = DEFAULT_VIEWS) -> dict:  # fmt: skip
    """Each noise level's summary, or {"not_summarised": error} where its references failed or summarising raised."""
    failed = [(tuple(e["job"][1]), e["job"][2]) for e in errors if e["job"][0] == "references"]
    out = {}
    for s in sigmas:
        try:
            if any(sigma == s for _, sigma in failed):
                raise ValueError(f"the references of cells {[c for c, sigma in failed if sigma == s]} failed")
            out[str(s)] = summarise(runs, baselines[str(s)], cells, s, views)
        except Exception as exc:  # the report is still written, with its runs, as train_agent.py's is
            out[str(s)] = {"not_summarised": repr(exc)}
    return out


def pairing_defects(runs: list[dict], views: tuple[str, ...] = DEFAULT_VIEWS) -> list[str]:
    """Every (cell, noise, agent, seed) whose views did not train one after the other in one process, in `views` order,
    or whose full and zeroed plain views did not start from the same weights (the native view's first layer is narrower,
    so its weights differ by construction)."""
    pairs: dict[tuple, dict[str, dict]] = {}
    for r in runs:
        pairs.setdefault((r["lam"], r["delay"], r["sigma"], r["variant"], r["seed"]), {})[r["view"]] = r
    defects = []
    for key, pair in sorted(pairs.items()):
        if set(pair) != set(views):
            defects.append(f"{key}: views {sorted(pair)} only")
            continue
        hosts = [pair[v]["host"] for v in views]
        if len({h["pid"] for h in hosts}) != 1 or any(b["job_in_process"] != a["job_in_process"] + 1 for a, b in zip(hosts, hosts[1:])):
            defects.append(f"{key}: not one process, one view after the other")
        elif any({k: v for k, v in h.items() if k != "job_in_process"} != {k: v for k, v in hosts[0].items() if k != "job_in_process"} for h in hosts):
            defects.append(f"{key}: host records differ")
        elif ("plain-mdp" in pair and all("parameter_sha256" in pair[v] for v in ("full", "plain-mdp"))
              and pair["full"]["parameter_sha256"]["initial"] != pair["plain-mdp"]["parameter_sha256"]["initial"]):  # fmt: skip
            defects.append(f"{key}: the full and zeroed views started from different weights")
    return defects


def write_checkpoints(out: Path, launch_id: str, run: dict) -> list[dict]:
    """A run's checkpoints under out/checkpoints/dev/<launch id>/, named by agent, view, cell, noise and seed."""
    written = []
    for decisions, blob in run.pop("checkpoints", []):
        name = f"{run['variant']}_{run['view']}_lam{run['lam']}_delay{run['delay']}_sigma{run['sigma']}_seed{run['seed']}_q{decisions}.pt"
        relative = Path("checkpoints") / "dev" / launch_id / name
        (out / relative).parent.mkdir(parents=True, exist_ok=True)
        (out / relative).write_bytes(blob)
        written.append({"path": relative.as_posix(), "decisions": decisions, "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)})
    return written


def _fmt(ci: list[float] | None, value: float | None = None) -> str:
    if ci is None:
        return "[no interval]"
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if value is None else f"{value:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"


def text_reading(report: dict, control: str | None) -> str:
    lines = [f"{report['launch_id']}  dev tier, class sizes {report['class_structure']['class_sizes']}, condition {report['condition']}, "
             f"{report['args']['quarters']} decisions, seeds {report['args']['seeds']}, {report['args']['episodes']} episodes; "
             f"plain-mdp is the labelled ablation, full is the method's observation",
             f"pairing defects: {report['pairing_defects'] or 'none'}"]  # fmt: skip
    for sigma, by_variant in report["summary"].items():
        if "not_summarised" in by_variant:
            lines.append(f"\nnoise {sigma}: not summarised ({by_variant['not_summarised']})")
            continue
        for variant, block in by_variant.items():
            first = next(iter(block["cells"].values()))
            keys = [c[2] for c in CONTRASTS if c[2] in first]
            control_gap = block["cells"].get(control, {}).get(keys[0]) if control and keys else None
            beside = f"control {control} {keys[0]} {control_gap['mean']:+.4f} {_fmt(control_gap['ci95'])} {control_gap['reading']}" if control_gap and control_gap["mean"] is not None else "no control cell"
            lines.append(f"\nnoise {sigma}, {variant} at {report['sac_config'][variant]['temperature']} alpha {report['sac_config'][variant]['alpha']}  ({beside})")
            for cell, s in block["cells"].items():
                views = "   ".join(f"{v} {_fmt(s[v]['ci95'], s[v]['mean']) if s[v]['mean'] is not None else 'no runs'} learned {s[v]['runs_learned']}/{s[v]['runs']} diverged {s[v]['diverged']}"
                                   for v in VIEWS if v in s)  # fmt: skip
                lines.append(f"  cell {cell:7} {views}")
                for key in keys:
                    g, other = s[key], key.split(" minus ")[1].split(" (")[0]
                    if g["mean"] is None:
                        lines.append(f"           {key}: no paired seeds")
                        continue
                    lines.append(f"           {key} {g['mean']:+.4f} {_fmt(g['ci95'])} IQM {g['iqm']:+.4f} P({other} fails less) {g[f'probability_{other}_fails_less']:.2f}"
                                 f" {other} lower on {g[f'seeds_where_{other}_fails_less']}/{g['n']} -> {g['reading']};  argmax {g['argmax']['mean']:+.4f} {_fmt(g['argmax']['ci95'])} {g['argmax']['reading']}")
                lines.append("           references: " + "   ".join(f"{name} {value:.4f}" for name, value in s["references"].items()))
            for welch_key in [c[3] for c in CONTRASTS if c[3] and c[3] in block]:
                for label, c in block[welch_key].items():
                    mean = f"{c['mean']:+.4f}" if c["mean"] is not None else "n/a"
                    lines.append(f"  {welch_key.replace(' between cells (Welch)', '')} {label}: {mean} {_fmt(c['ci95'])} -> {c['reading']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=("dev",), required=True, help="this diagnostic runs on dev seeds only")
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--class-sizes", type=int, nargs="+", default=list(CLASS_SIZES), metavar="N")
    parser.add_argument("--cells", nargs="+", default=list(CELLS), metavar="LAM:DELAY")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.2])
    parser.add_argument("--quarters", type=int, default=12_000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=list(DEFAULT_VIEWS), help="the full view and at least one plain-MDP view, in training order")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="SACConfig overrides for both agents")
    for variant in VARIANTS:
        parser.add_argument(f"--set-{variant}", nargs="*", default=[], metavar="KEY=VALUE", help=f"{variant}'s own per-agent fields")
    parser.add_argument("--out", type=Path, default=Path("runs/value_of_coupling"))
    args = parser.parse_args()
    tier = load_tiers(ROOT / "seeds.yaml")["dev"]
    args.seeds = list(tier[:DEFAULT_SEEDS]) if args.seeds is None else args.seeds
    if set(args.seeds) - set(tier) or len(set(args.seeds)) != len(args.seeds):
        parser.error(f"--seeds must be distinct dev seeds in [{tier.start}, {tier.stop - 1}]")
    if not 1 <= args.episodes <= len(tier):
        parser.error(f"--episodes must lie in [1, {len(tier)}]")
    if len(args.class_sizes) < 2 or min(args.class_sizes) < 1:
        parser.error("--class-sizes needs at least two classes of at least one drug each")
    try:
        cells = [parse_cell(c) for c in args.cells]
    except ValueError as exc:
        parser.error(str(exc))
    if len(set(cells)) != len(cells):
        parser.error("--cells must be distinct")
    views = tuple(args.views)
    if len(set(views)) != len(views) or views[0] != "full" or len(views) < 2:
        parser.error("--views must start with full and name at least one plain-MDP view, each once")
    shared = _parse_overrides(parser, args.set, args.quarters)
    for key, refused in LEAKS.items():
        if key in shared and refused(shared[key]):
            parser.error(f"--set {key}={shared[key]} would let the plain-MDP view's agent read what the view removes; this driver refuses it")
    overrides = variant_overrides(parser, shared, {"oc-sac": args.set_oc_sac, "sac": args.set_sac}, args.quarters)
    if args.out.exists() and not args.out.is_dir():
        parser.error(f"--out {args.out} exists and is not a directory")
    args.out.mkdir(parents=True, exist_ok=True)
    from ocmdp.agents.oc_sac import SACConfig

    git, fields = git_state(), platform_fields()
    sizes = tuple(args.class_sizes)
    launch_id = f"ablation_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    gamma = SACConfig(**{"total_quarters": args.quarters, **shared}).gamma
    jobs = [(cell, s, v, seed, args.quarters, args.episodes, overrides[v], tier.start, sizes, args.condition, views)
            for s in args.sigmas for cell in cells for v in VARIANTS for seed in args.seeds]  # fmt: skip
    runs, references, errors = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(evaluate_references, (cell, s, args.episodes, tier.start, sizes, gamma)): ("references", cell, s)
                   for s in args.sigmas for cell in cells}  # fmt: skip
        futures |= {pool.submit(train_views, job): ("views", *job[:4]) for job in jobs}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:  # recorded, so the jobs that finished are kept and the report is still written
                errors.append({"job": list(futures[future]), "error": repr(exc)})
                continue
            (references.append if futures[future][0] == "references" else runs.extend)(result)
    if errors:
        print(f"{len(errors)} jobs failed:\n  " + "\n  ".join(f"{e['job']}: {e['error']}" for e in errors), file=sys.stderr)
    runs.sort(key=lambda r: (r["sigma"], r["lam"], r["delay"], r["variant"], r["seed"], VIEWS.index(r["view"])))
    for run in runs:
        run["checkpoints"] = write_checkpoints(args.out, launch_id, run)
    toy = make_env(0.0, sizes).unwrapped
    baselines = {str(s): {cell_key(r["lam"], r["delay"]): r["baselines"] for r in references if r["sigma"] == s} for s in args.sigmas}
    report = {
        "launch_id": launch_id, "tier": "dev", "condition": args.condition, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "views": {v: description for v, description in VIEW_DESCRIPTIONS.items() if v in views},
        "args": {k: (v.as_posix() if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "git": git, "git_at_finish": git_state(), "platform_fingerprint": fields["platform_fingerprint"],
        "backend": {"name": "local", "platform": platform.platform(), "workers": args.workers,
                    "packages": {name: version(name) for name in ("numpy", "torch", "gymnasium")}},
        "evaluation_episode_seeds": [tier.start + e + 10_000 for e in range(args.episodes)],
        "instance": {k: v for k, v in asdict(toy.config).items() if k not in ("resistance_noise", "lam", "delay")},
        "cells": [{"lam": lam, "delay": delay} for lam, delay in cells],
        "class_structure": {"class_sizes": list(sizes), "imbalance_kl_nats": imbalance_kl(sizes)},
        "sac_config": {v: asdict(SACConfig(**{"total_quarters": args.quarters, **overrides[v], **VARIANTS[v], "drug_embedding": CONDITIONS[args.condition]}))
                       for v in VARIANTS},
        "pairing_defects": pairing_defects(runs, views),
        "errors": errors,
        "runs": runs,
        "baselines": baselines,
    }  # fmt: skip
    # every run and reference on disk before anything is summarised, so a failure past this point loses no evaluation
    (args.out / f"{launch_id}.raw.json").write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    report["summary"] = summaries(runs, baselines, cells, args.sigmas, errors, views)
    path = args.out / f"{launch_id}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    control = cell_key(0.0, 0) if (0.0, 0) in cells else None
    try:
        text = text_reading(report, control)
    except Exception as exc:  # the JSON report above holds everything; only the printed reading is lost
        text = f"{launch_id}: the text reading failed ({exc!r}); read {path.name}\n"
    (args.out / f"{launch_id}.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"Report: {path}")
    if report["pairing_defects"]:
        print("pairing defects:\n  " + "\n  ".join(report["pairing_defects"]), file=sys.stderr)
    return 1 if report["pairing_defects"] or errors else 0


if __name__ == "__main__":
    sys.exit(main())
