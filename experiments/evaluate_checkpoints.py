"""Evaluate the saved agents of training reports on instances they were not trained on: a robustness diagnostic.

    python experiments/evaluate_checkpoints.py runs/<folder>/train_<stamp>_<pid>.json [...] --family robustness
    python experiments/evaluate_checkpoints.py runs/<folder>/train_<stamp>_<pid>.json --instances training cross:rho=0.3,spread=0.3,seed=0

Every final checkpoint of every run in the given reports is rebuilt (ocmdp.agents.oc_sac.load_checkpoint) and
rolled out, sampling from its policy, on each named instance, on the evaluation episodes the report records, so
the two agents of a seed stay paired and every instance is scored on the same episodes. The instance "training"
is the one the report trained on, and on it each run's recomputed per-episode failure rates must equal the
report's: the loader and the harness are checked before any perturbed number is read.

Instances, written as "kind:key=value,...":
    training                        the report's instance
    cross:rho=R,spread=S,seed=N     every drug's row of C perturbed: on-mechanism entries scaled by 1 - u with
                                    u ~ U[0, S], off-mechanism entries set to v ~ U[0, R]; the agents keep
                                    the training C as their observation map and embeddings, since they cannot
                                    know the perturbation (the dynamics use the perturbed C)
    rates:factor=F                  kappa and delta both scaled by F
    noise:sigma=S                   resistance noise S in the dynamics
    observe:noise=SD                Gaussian noise of standard deviation SD on the observed resistance
    observe:delay=Q                 the observed resistance is Q quarters stale
    shock:mechanism=J,factor=F      mechanism J's acquisition rate kappa_J multiplied by F, every other parameter at the
                                    training instance's values (a per-mechanism kappa tuple)
--family names a fixed family (FAMILIES): "robustness", planned with decisions/2026-12-05-oc-sac-vs-sac.md, and
"mechanism_shock", one member per mechanism class of (8,5,4,2,1) doubling that mechanism's kappa.

Per instance the uniform policy and the every-quarter replanner (which knows the perturbed kernel) are also
rolled out, so "runs learned" keeps train_agent.py's meaning: more than half the replanner's gain over uniform.
Writes a JSON report to --out (default runs/oc_sac_vs_sac/eval/).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from observation_wrappers import DelayedResistance, NoisyResistance
from train_agent import REPLANNER, VARIANTS, git_state, iqm, probability_of_improvement

FAMILIES = {
    "robustness": (
        "training",
        "cross:rho=0.1,spread=0.1,seed=0",
        "cross:rho=0.3,spread=0.3,seed=0",
        "cross:rho=0.3,spread=0.3,seed=1",
        "rates:factor=1.5",
        "rates:factor=0.6667",
        "noise:sigma=0.2",
        "noise:sigma=0.4",
        "observe:noise=0.05",
        "observe:noise=0.1",
        "observe:delay=1",
    ),
    "mechanism_shock": tuple(f"shock:mechanism={j},factor=2" for j in range(5)),
}
RECOMPUTE_TOLERANCE = 1e-9


def parse_instance(spec: str) -> tuple[str, dict[str, float]]:
    kind, _, rest = spec.partition(":")
    params = {}
    for pair in filter(None, rest.split(",")):
        key, _, value = pair.partition("=")
        if not value:
            raise ValueError(f"instance {spec!r}: {pair!r} is not key=value")
        params[key] = float(value)
    expected = {"training": set(), "cross": {"rho", "spread", "seed"}, "rates": {"factor"}, "noise": {"sigma"}, "observe": None,
                "shock": {"mechanism", "factor"}}  # fmt: skip
    if kind not in expected:
        raise ValueError(f"instance {spec!r}: unknown kind {kind!r}")
    if kind == "observe":
        if set(params) not in ({"noise"}, {"delay"}):
            raise ValueError(f"instance {spec!r}: observe takes exactly one of noise=SD or delay=Q")
    elif set(params) != expected[kind]:
        raise ValueError(f"instance {spec!r}: needs exactly {sorted(expected[kind])}")
    return kind, params


def perturbed_cross_resistance(matrix: np.ndarray, rho: float, spread: float, seed: int) -> np.ndarray:
    """Rows of C with the off-mechanism entries raised to U[0, rho] and the on-mechanism entries scaled by 1 - U[0, spread]."""
    if not (0.0 <= rho <= 1.0 and 0.0 <= spread < 1.0):
        raise ValueError(f"need rho in [0, 1] and spread in [0, 1), got {rho} and {spread}")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(11,)))
    on = matrix > 0
    scaled = matrix * (1.0 - spread * rng.uniform(size=matrix.shape))
    off = rho * rng.uniform(size=matrix.shape)
    return np.where(on, scaled, off)


def build_env(report: dict, sigma: float, spec: str):
    """The evaluation environment for one instance: the perturbed toy under the training observation map, then any wrapper."""
    from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv
    from ocmdp.envs.wrappers import MechanismObservation

    kind, params = parse_instance(spec)
    fields = dict(report["instance"])
    fields["cross_resistance"] = tuple(tuple(row) for row in fields["cross_resistance"])
    training_c = np.array(fields["cross_resistance"], dtype=np.float64)
    fields["resistance_noise"] = sigma
    for name in ("kappa", "delta", "r0"):
        if isinstance(fields[name], list):
            fields[name] = tuple(fields[name])
    if fields["mu0"] is not None:
        fields["mu0"] = tuple(fields["mu0"])
    if kind == "cross":
        perturbed = perturbed_cross_resistance(training_c, params["rho"], params["spread"], int(params["seed"]))
        fields["cross_resistance"] = tuple(tuple(float(x) for x in row) for row in perturbed)
    elif kind == "rates":
        fields["kappa"] = _scale(fields["kappa"], params["factor"])
        fields["delta"] = _scale(fields["delta"], params["factor"])
    elif kind == "noise":
        fields["resistance_noise"] = params["sigma"]
    elif kind == "shock":
        n_mech, j = training_c.shape[1], int(params["mechanism"])
        if not 0 <= j < n_mech:
            raise ValueError(f"shock mechanism {j} is not one of the {n_mech} mechanisms")
        kappa = fields["kappa"] if isinstance(fields["kappa"], tuple) else (fields["kappa"],) * n_mech
        fields["kappa"] = tuple(k * params["factor"] if i == j else k for i, k in enumerate(kappa))
    toy = ToyOCMDPEnv(ToyConfig(**fields))
    mapping = training_c if report["condition"] == "c-given" else np.eye(toy.coupling.n_drugs)
    env = MechanismObservation(toy, mechanism_map=mapping)
    if kind == "observe":
        env = NoisyResistance(env, params["noise"]) if "noise" in params else DelayedResistance(env, int(params["delay"]))
    return env


def _scale(value, factor: float):
    return tuple(v * factor for v in value) if isinstance(value, tuple) else value * factor


def final_checkpoints(report_path: Path, report: dict) -> list[dict]:
    """One entry per run that trained: its variant, sigma, seed, decisions and the final checkpoint's path."""
    out = []
    for run in report["runs"]:
        if "diverged" in run or not run.get("checkpoints"):
            continue
        final = max(run["checkpoints"], key=lambda c: c["decisions"])
        out.append({"variant": run["variant"], "sigma": run["sigma"], "seed": run["seed"], "decisions": final["decisions"],
                    "path": str(report_path.parent / final["path"]), "sha256": final["sha256"],
                    "recorded_expected_failure_rate": run["expected_failure_rate"]})  # fmt: skip
    return out


def _rollouts(env, policy, seeds: list[int]) -> list[float]:
    from ocmdp.eval.metrics import expected_failure_rate
    from ocmdp.eval.rollout import rollout

    return [expected_failure_rate(rollout(env, policy, seed)) for seed in seeds]


def evaluate_agent(job: tuple) -> dict:
    import torch

    from ocmdp.agents.oc_sac import QuarterlyChoicePolicy, load_checkpoint

    report_path, report, entry, spec, seeds = job
    torch.set_num_threads(1)
    blob = Path(entry["path"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"{entry['path']} does not match the SHA-256 its report records")
    agent, decisions = load_checkpoint(blob)
    env = build_env(report, entry["sigma"], spec)
    policy = QuarterlyChoicePolicy(agent.choose, env.action_space.n, entry["variant"])
    rates = _rollouts(env, policy, seeds)
    return {"report": report_path.name, "instance": spec, **{k: entry[k] for k in ("variant", "sigma", "seed")}, "decisions": decisions,
            "expected_failure_rate": rates}  # fmt: skip


def evaluate_baselines(job: tuple) -> dict:
    import torch

    from ocmdp.baselines.heuristics import uniform_mixing
    from ocmdp.baselines.oracle import FullInformationOracle

    report_path, report, sigma, spec, seeds = job
    torch.set_num_threads(1)
    env = build_env(report, sigma, spec)
    policies = [uniform_mixing(env.action_space.n), FullInformationOracle(env, replan_every=1, name=REPLANNER)]
    return {"report": report_path.name, "instance": spec, "sigma": sigma, "baselines": {p.name: _rollouts(env, p, seeds) for p in policies}}


def t_ci95(values) -> list[float]:
    from ocmdp.eval.vv import aggregate

    agg = aggregate(values)
    half = agg["ci95"] or 0.0
    return [agg["mean"] - half, agg["mean"] + half]


def summarise(results: list[dict], baselines: list[dict]) -> dict:
    """Per (report, instance, sigma): each variant's mean, interval, IQM and runs learned, and the paired difference."""
    out = {}
    for b in baselines:
        key = f"{b['report']} | {b['instance']} | sigma {b['sigma']}"
        uniform, replanner = np.mean(b["baselines"]["uniform"]), np.mean(b["baselines"][REPLANNER])
        rows = [r for r in results if (r["report"], r["instance"], r["sigma"]) == (b["report"], b["instance"], b["sigma"])]
        per_variant = {}
        for variant in VARIANTS:
            per_seed = {r["seed"]: float(np.mean(r["expected_failure_rate"])) for r in rows if r["variant"] == variant}
            rates = np.array(list(per_seed.values()))
            share = (uniform - rates) / (uniform - replanner)
            per_variant[variant] = {"per_seed": per_seed, "mean": float(rates.mean()), "ci95": t_ci95(rates), "iqm": iqm(rates),
                                    "runs_learned": int(np.sum(share > 0.5)), "runs": len(rates)}  # fmt: skip
        shared = sorted(set(per_variant["oc-sac"]["per_seed"]) & set(per_variant["sac"]["per_seed"]))
        diffs = [per_variant["oc-sac"]["per_seed"][s] - per_variant["sac"]["per_seed"][s] for s in shared]
        out[key] = {
            "baselines": {"uniform": float(uniform), REPLANNER: float(replanner)},
            **per_variant,
            "oc-sac minus sac (paired by seed)": {
                "mean": float(np.mean(diffs)), "ci95": t_ci95(diffs), "iqm": iqm(diffs), "n": len(diffs),
                "probability_oc_sac_fails_less": probability_of_improvement([per_variant["oc-sac"]["per_seed"][s] for s in shared],
                                                                            [per_variant["sac"]["per_seed"][s] for s in shared]),
                "seeds_where_oc_sac_fails_less": int(np.sum(np.asarray(diffs) < 0)),
            },  # fmt: skip
        }
    return out


def check_recomputation(results: list[dict], entries: dict[str, list[dict]]) -> list[str]:
    """On the training instance each run's recomputed per-episode failure rates must equal the report's."""
    problems = []
    for r in results:
        if r["instance"] != "training":
            continue
        entry = next(e for e in entries[r["report"]] if (e["variant"], e["sigma"], e["seed"]) == (r["variant"], r["sigma"], r["seed"]))
        recorded, recomputed = np.asarray(entry["recorded_expected_failure_rate"]), np.asarray(r["expected_failure_rate"])
        if recorded.shape != recomputed.shape or np.abs(recorded - recomputed).max() > RECOMPUTE_TOLERANCE:
            problems.append(f"{r['report']} {r['variant']} sigma {r['sigma']} seed {r['seed']}: recomputed failure rates differ from the report's")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path, nargs="+", help="training reports whose final checkpoints are evaluated")
    parser.add_argument("--family", choices=tuple(FAMILIES), help="a fixed family of instances")
    parser.add_argument("--instances", nargs="+", metavar="SPEC", help="instances, as the module docstring writes them")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=Path("runs/oc_sac_vs_sac/eval"))
    args = parser.parse_args()
    if bool(args.family) == bool(args.instances):
        parser.error("give exactly one of --family or --instances")
    specs = list(FAMILIES[args.family]) if args.family else args.instances
    if "training" not in specs:
        specs = ["training", *specs]  # the self-check is never skipped
    for spec in specs:
        try:
            parse_instance(spec)
        except ValueError as exc:
            parser.error(str(exc))
    if args.out.exists() and not args.out.is_dir():
        parser.error(f"--out {args.out} exists and is not a directory")

    reports, entries, sources = {}, {}, []
    for path in args.reports:
        text = path.read_bytes()
        report = json.loads(text)
        reports[path.name] = (path, report)
        entries[path.name] = final_checkpoints(path, report)
        sources.append({"path": str(path), "sha256": hashlib.sha256(text).hexdigest(), "tier": report["args"]["tier"],
                        "launch_id": report["launch_id"], "runs_with_checkpoints": len(entries[path.name])})  # fmt: skip
        if report["args"]["tier"] != "dev":
            parser.error(f"{path} is a {report['args']['tier']}-tier report; this diagnostic reads dev reports only")
    agent_jobs, baseline_jobs = [], []
    for name, (path, report) in reports.items():
        seeds = report["evaluation_episode_seeds"]
        for spec in specs:
            for sigma in sorted({e["sigma"] for e in entries[name]}):
                baseline_jobs.append((path, report, sigma, spec, seeds))
            for entry in entries[name]:
                agent_jobs.append((path, report, entry, spec, seeds))
    with ProcessPoolExecutor(args.workers) as pool:
        baseline_futures = [pool.submit(evaluate_baselines, job) for job in baseline_jobs]
        results = list(pool.map(evaluate_agent, agent_jobs))
        baselines = [f.result() for f in baseline_futures]
    problems = check_recomputation(results, entries)
    summary = summarise(results, baselines)

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"eval_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.json"
    out_path.write_text(json.dumps({
        "sources": sources, "instances": specs, "git": git_state(), "recomputation_problems": problems,
        "results": results, "baselines": baselines, "summary": summary,
    }, indent=2), encoding="utf-8", newline="\n")  # fmt: skip
    for problem in problems:
        print(f"recomputation problem: {problem}")
    for key, row in summary.items():
        d = row["oc-sac minus sac (paired by seed)"]
        print(f"\n{key}: uniform {row['baselines']['uniform']:.4f}, replanner {row['baselines'][REPLANNER]:.4f}")
        for variant in VARIANTS:
            v = row[variant]
            print(f"  {variant:7} mean {v['mean']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}] IQM {v['iqm']:.4f} learned {v['runs_learned']}/{v['runs']}")
        print(f"  oc-sac - sac {d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] IQM {d['iqm']:+.4f} P(oc-sac fails less) "
              f"{d['probability_oc_sac_fails_less']:.2f} lower on {d['seeds_where_oc_sac_fails_less']}/{d['n']}")  # fmt: skip
    print(f"\nReport: {out_path}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
