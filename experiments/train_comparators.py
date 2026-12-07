"""Train a reference agent and one or more comparators on paired seeds and compare them: a dev diagnostic.

    python experiments/train_comparators.py --tier dev --condition c-given --class-sizes 8 5 4 2 1 --seeds 0 1 2 3 4 \\
        --quarters 12000 --reference oc-sac --comparator mech-sac --set temperature=fixed alpha=0.1
    python experiments/train_comparators.py --tier dev --condition c-given --seeds 0 1 2 --comparator sac double-dqn ppo \\
        --set temperature=fixed alpha=0.03 --set-comparator sac:alpha=0.1

The SAC-family agents share experiments/train_agent.py's code path (ocmdp.agents.oc_sac) and differ only in the
settings COMPARATORS fixes for them; every other setting comes from --set and is equal for all of them. --set-reference
gives the reference the per-agent fields train_agent.py allows (temperature, alpha, target fraction, critic entropy);
--set-comparator gives the comparators those and their own temperatures (state_entropy, state_entropy_k,
hybrid_within_ratio), to every SAC-family comparator, or to one when written VARIANT:KEY=VALUE. The DQN and PPO
comparators run at their published configurations (ocmdp/agents/dqn.py, ocmdp/agents/ppo.py); --set does not reach
them, and VARIANT:KEY=VALUE may change a field of their own configuration. Every agent of a seed trains one after
the other in one process and is evaluated on the same episodes. The SAC-family agents and DQN start their training
episodes from the same reset seeds in the same order; PPO starts the same seeds in the order its environments finish
episodes. Every agent's random streams are seeded alike, but the families draw from them differently, so only the
SAC-family agents share their draws: the network initialisation and the replay sampling order, as train_agent.py's
pairs do.

    oc-sac       pushforward entropy over the drug-level actor (the method)
    sac          action entropy over drugs (standard discrete SAC)
    mech-sac     SAC over a mechanism-level action space: the actor chooses a class, uniform inside it, with the
                 entropy of that choice: Hybrid SAC's chain-rule split (arXiv 1912.11077) with the within-class choice fixed uniform
    hybrid-sac   an interpolant built on Hybrid SAC's chain-rule split, alpha H(class) + r alpha E[H(drug | class)],
                 r = hybrid_within_ratio, with one fixed alpha and a fixed r, not the published method's two learned
                 temperatures; with tied embeddings the within-class choice is uniform whatever r is, so r scales
                 SAC's pull toward large classes
    state-sac    SAC with action entropy plus a replay novelty bonus beta log(1 + d_k) over occupancy features (RE3's
                 form, beta = state_entropy, 0.1 unless set), after the state-entropy regulariser of arXiv 2506.07085
                 but not its estimator: the neighbours come from a replay batch of the whole run, not from the current
                 policy's states; the configuration is this project's
    sim-sac      OC-SAC's entropy in the similarity-sensitive form over the drug embeddings (the rows of C), the
                 sensitivity analysis beside the hard class map on a measured instance
    double-dqn   Double DQN, m-dqn Munchausen DQN: RL Baselines3 Zoo's tuned small-task DQN block (ocmdp/agents/dqn.py)
    ppo          PPO with an entropy bonus over drugs: RL Baselines3 Zoo's CartPole-v1 block (ocmdp/agents/ppo.py)

Every agent is evaluated both sampling from its policy and taking its most probable drug, and the summary pairs each
comparator with the reference in both modes (greedy DQN gives the same drug either way; the library behind the PPO
configuration evaluates its most probable action). A variant whose every run diverged keeps its row of counts and gets
no interval, so one such variant cannot stop the report from being written. Beside the uniform-over-drugs null and the
every-quarter replanner, the uniform-over-mechanisms null (experiments/reference_policies.py) is evaluated on the same
episodes. Dev tier only. Writes a JSON report and the
final checkpoints to --out (default runs/oc_sac_vs_sac/).
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from reference_policies import uniform_over_mechanisms
from train_agent import (CONDITIONS, DEFAULT_SEEDS, JOB_THREADS, PER_AGENT_FIELDS, REPLANNER, ROOT, _episode_stats, _parse_overrides,
                         _policy_entropy, _rollouts, git_state, host, imbalance_kl, iqm, load_tiers, make_env, pin_interop_threads,
                         platform_fields, probability_of_improvement, write_checkpoints)  # fmt: skip

COMPARATORS = {
    "oc-sac": {"entropy": "pushforward"},
    "sac": {"entropy": "action"},
    "mech-sac": {"entropy": "pushforward", "actor": "class"},
    "hybrid-sac": {"entropy": "hybrid"},
    "state-sac": {"entropy": "action"},
    "sim-sac": {"entropy": "similarity"},
    "double-dqn": {"target": "double"},
    "m-dqn": {"target": "munchausen"},
    "ppo": {},
}
FAMILY = {"double-dqn": "dqn", "m-dqn": "dqn", "ppo": "ppo"}  # every other variant is SAC-family
DEFAULTS = {"state-sac": {"state_entropy": 0.1}}  # a comparator's own temperature unless --set-comparator gives another
COMPARATOR_FIELDS = (*PER_AGENT_FIELDS, "state_entropy", "state_entropy_k", "hybrid_within_ratio")  # what --set-comparator may set


def family(variant: str) -> str:
    return FAMILY.get(variant, "sac")


def agent_config(variant: str, quarters: int, overrides: dict, condition: str):
    """The configuration a variant trains with: its family's config class, its overrides, then what COMPARATORS fixes."""
    from ocmdp.agents.dqn import DQNConfig
    from ocmdp.agents.oc_sac import SACConfig
    from ocmdp.agents.ppo import PPOConfig

    config_class = {"sac": SACConfig, "dqn": DQNConfig, "ppo": PPOConfig}[family(variant)]
    return config_class(**{"total_quarters": quarters, **overrides, **COMPARATORS[variant], "drug_embedding": CONDITIONS[condition]})


def train_one(variant: str, sigma: float, seed: int, quarters: int, episodes: int, overrides: dict, first_episode: int, sizes: tuple,
              condition: str, matrix: tuple | None = None) -> dict:  # fmt: skip
    import torch

    from ocmdp.agents import dqn, oc_sac, ppo
    from ocmdp.agents.oc_sac import QuarterlyChoicePolicy, parameter_sha256

    torch.set_num_threads(JOB_THREADS)
    env = make_env(sigma, class_sizes=sizes, matrix=matrix, condition=condition)
    cfg = agent_config(variant, quarters, overrides, condition)
    module = {"sac": oc_sac, "dqn": dqn, "ppo": ppo}[family(variant)]
    start = time.time()
    try:
        # PPO steps several environments at once, each built as this one is
        result = module.train(env if module is not ppo else (lambda: make_env(sigma, class_sizes=sizes, matrix=matrix, condition=condition)), cfg, seed)
    except FloatingPointError as exc:
        return {"variant": variant, "sigma": sigma, "seed": seed, "host": host(), "diverged": str(exc), "diverged_at_decision": exc.decisions}
    agent = result.agent
    trained = cfg.rollouts * cfg.n_envs * cfg.n_steps if module is ppo else cfg.total_quarters  # PPO runs whole rollouts only
    observations = []

    def choose(obs, rng):
        observations.append(np.array(obs, dtype=np.float32))
        return agent.choose(obs, rng)

    policy = QuarterlyChoicePolicy(choose, env.action_space.n, variant)
    argmax = QuarterlyChoicePolicy(lambda obs, rng: agent.choose(obs, rng, greedy=True), env.action_space.n, variant)
    logs = _rollouts(env, policy, episodes, first_episode)
    classes = env.unwrapped.coupling.identical_row_classes()
    return {
        "variant": variant, "sigma": sigma, "seed": seed, "seconds": time.time() - start, "host": host(), "decisions_trained": trained,
        "parameter_sha256": {**result.parameter_sha256, "final": parameter_sha256(agent)},
        "learning_curve": [float(np.mean(result.episode_failure[i : i + 25])) for i in range(0, len(result.episode_failure), 25)],
        **_episode_stats(env, logs, cfg.gamma),
        "policy_entropy": _policy_entropy(np.stack([agent.probs(obs) for obs in np.stack(observations)]), classes),
        "alpha_path": result.alpha, "entropy_path": result.entropy, "xi_path": result.xi,
        "alpha_at_evaluation": float(agent.temperature()),
        "entropy_range": {"floor": agent.entropy_floor, "maximum": agent.entropy_max, "target": agent.entropy_target},
        "argmax": _episode_stats(env, _rollouts(env, argmax, episodes, first_episode), cfg.gamma),
        "checkpoints": [(trained, module.checkpoint_bytes(agent, trained))],
    }  # fmt: skip


def train_pair(job: tuple) -> list[dict]:
    pin_interop_threads()
    variants, sigma, seed, quarters, episodes, overrides, first_episode, sizes, condition, matrix = job
    return [train_one(v, sigma, seed, quarters, episodes, overrides[v], first_episode, sizes, condition, matrix) for v in variants]


def evaluate_references(job: tuple) -> dict:
    import torch

    from ocmdp.baselines.heuristics import uniform_mixing
    from ocmdp.baselines.oracle import FullInformationOracle

    sigma, episodes, first_episode, sizes, gamma, matrix = job
    torch.set_num_threads(JOB_THREADS)
    env = make_env(sigma, class_sizes=sizes, matrix=matrix)
    classes = env.unwrapped.coupling.identical_row_classes()
    policies = [uniform_mixing(env.action_space.n), uniform_over_mechanisms(classes, env.action_space.n),
                FullInformationOracle(env, replan_every=1, name=REPLANNER)]  # fmt: skip
    return {"sigma": sigma, "baselines": {p.name: _episode_stats(env, _rollouts(env, p, episodes, first_episode), gamma) for p in policies}}


def t_ci95(values) -> list[float] | None:
    """The 95% t-interval of the mean, or None with fewer than two values, where there is no spread to report."""
    from ocmdp.eval.vv import aggregate

    if len(values) < 2:
        return None
    agg = aggregate(values)
    return [agg["mean"] - agg["ci95"], agg["mean"] + agg["ci95"]]


def _interval(ci: list[float] | None, sign: str = "") -> str:
    return "[no interval]" if ci is None else f"[{ci[0]:{sign}.4f}, {ci[1]:{sign}.4f}]"


def summarise(runs: list[dict], baselines: dict, sigma: float, variants: tuple[str, ...]) -> dict:
    """Per-variant rows, and each comparator's paired difference from the reference (the first variant), by seed."""
    uniform = float(np.mean(baselines["uniform"]["expected_failure_rate"]))
    replanner = float(np.mean(baselines[REPLANNER]["expected_failure_rate"]))
    out = {"baselines": {name: {"mean": float(np.mean(b["expected_failure_rate"])), "ci95": t_ci95(b["expected_failure_rate"])} for name, b in baselines.items()}}
    per_seed, per_seed_argmax = {}, {}
    for v in variants:
        done = [r for r in runs if r["variant"] == v and r["sigma"] == sigma and "diverged" not in r]
        diverged = sum(1 for r in runs if r["variant"] == v and r["sigma"] == sigma and "diverged" in r)
        per_seed[v] = {r["seed"]: float(np.mean(r["expected_failure_rate"])) for r in done}
        per_seed_argmax[v] = {r["seed"]: float(np.mean(r["argmax"]["expected_failure_rate"])) for r in done}
        if not done:  # every run diverged: the counts only, so the report is still written
            out[v] = {"runs": diverged, "diverged": diverged, "runs_learned": 0}
            continue
        rates = np.array(list(per_seed[v].values()))
        out[v] = {
            "mean": float(rates.mean()), "ci95": t_ci95(rates), "iqm": iqm(rates),
            "runs_learned": int(np.sum((uniform - rates) / (uniform - replanner) > 0.5)),
            "runs": len(rates) + diverged,
            "diverged": diverged,
            "argmax_mean": float(np.mean(list(per_seed_argmax[v].values()))), "argmax_ci95": t_ci95(list(per_seed_argmax[v].values())),
            "policy_entropy": {k: float(np.mean([r["policy_entropy"][k] for r in done])) for k in ("action", "within_class")},
            "H_pushforward_occupancy": float(np.mean([r["H_pushforward"] for r in done])),
            "alpha_at_evaluation": float(np.mean([r["alpha_at_evaluation"] for r in done])),
        }  # fmt: skip
    reference, *comparators = variants
    for comparator in comparators:
        shared = sorted(set(per_seed[reference]) & set(per_seed[comparator]))
        if not shared:
            out[f"{comparator} minus {reference} (paired by seed)"] = {"n": 0, "seeds": []}
            continue
        diffs = [per_seed[comparator][s] - per_seed[reference][s] for s in shared]
        argmax_diffs = [per_seed_argmax[comparator][s] - per_seed_argmax[reference][s] for s in shared]
        out[f"{comparator} minus {reference} (paired by seed)"] = {
            "mean": float(np.mean(diffs)), "ci95": t_ci95(diffs), "iqm": iqm(diffs), "n": len(diffs), "seeds": shared,
            f"probability_{comparator}_fails_less": probability_of_improvement([per_seed[comparator][s] for s in shared], [per_seed[reference][s] for s in shared]),
            f"seeds_where_{comparator}_fails_less": int(np.sum(np.asarray(diffs) < 0)),
            "argmax": {"mean": float(np.mean(argmax_diffs)), "ci95": t_ci95(argmax_diffs), "iqm": iqm(argmax_diffs)},
        }  # fmt: skip
    return out


def per_variant_overrides(parser: argparse.ArgumentParser, shared: dict, reference: str, reference_pairs: list[str], comparators: list[str],
                          comparator_pairs: list[str], quarters: int) -> dict[str, dict]:  # fmt: skip
    """Each variant's configuration overrides.

    SAC-family variants take the shared --set overrides, then their DEFAULTS, then their own pairs: the reference's
    --set-reference pairs (PER_AGENT_FIELDS only) or the comparators' --set-comparator pairs (COMPARATOR_FIELDS), an
    unprefixed pair reaching every SAC-family comparator and VARIANT:KEY=VALUE only that one. DQN and PPO variants take
    only their own prefixed pairs, which may name any numeric or text field of their configuration.
    """
    from ocmdp.agents.dqn import DQNConfig
    from ocmdp.agents.ppo import PPOConfig

    own: dict[str, list[str]] = {reference: list(reference_pairs), **{c: [] for c in comparators}}
    for pair in reference_pairs:
        if pair.partition("=")[0] not in PER_AGENT_FIELDS:
            parser.error(f"--set-reference takes only {', '.join(PER_AGENT_FIELDS)}, got {pair!r}")
    for pair in comparator_pairs:
        target, _, setting = pair.rpartition(":")
        if target and target not in comparators:
            parser.error(f"--set-comparator {pair!r} names {target!r}, which is not a comparator of this launch")
        for variant in [target] if target else [c for c in comparators if family(c) == "sac"]:
            if family(variant) == "sac" and setting.partition("=")[0] not in COMPARATOR_FIELDS:
                parser.error(f"--set-comparator takes only {', '.join(COMPARATOR_FIELDS)} for a SAC-family comparator, got {pair!r}")
            own[variant].append(setting)
    out = {}
    for variant, pairs in own.items():
        flag = "--set-reference" if variant == reference else f"--set-comparator {variant}:"
        if family(variant) == "sac":
            base = {**shared, **DEFAULTS.get(variant, {})}
            out[variant] = {**base, **_parse_overrides(parser, pairs, quarters, flag, base=base)}
            continue
        config_class = {"dqn": DQNConfig, "ppo": PPOConfig}[family(variant)]
        defaults, values = asdict(config_class()), {}
        for pair in pairs:
            key, _, value = pair.partition("=")
            if key in ("total_quarters", "drug_embedding", *COMPARATORS[variant]) or type(defaults.get(key)) not in (int, float, str) or not value:
                parser.error(f"{flag} takes KEY=VALUE for a numeric or text field of {config_class.__name__} other than the run length, "
                             f"the drug embedding and what the variant fixes, got {pair!r}")  # fmt: skip
            try:
                values[key] = type(defaults[key])(value)
            except ValueError:
                parser.error(f"{flag} {key} needs a {type(defaults[key]).__name__}, got {value!r}")
        out[variant] = values
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=("dev",), required=True, help="this diagnostic runs on dev seeds only")
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--reference", choices=tuple(COMPARATORS), default="oc-sac")
    parser.add_argument("--comparator", choices=tuple(COMPARATORS), nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.0])
    parser.add_argument("--class-sizes", type=int, nargs="+", default=[8, 5, 4, 2, 1], metavar="N")
    parser.add_argument("--instance", help="a measured instance under data/instances/ (experiments/instances.py), in place of --class-sizes")
    parser.add_argument("--quarters", type=int, default=12_000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="SACConfig overrides for every SAC-family agent")
    parser.add_argument("--set-reference", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--set-comparator", nargs="*", default=[], metavar="[VARIANT:]KEY=VALUE")
    parser.add_argument("--out", type=Path, default=Path("runs/oc_sac_vs_sac"))
    args = parser.parse_args()
    if args.reference in args.comparator or len(set(args.comparator)) != len(args.comparator):
        parser.error("the comparators must be distinct and differ from the reference")
    if family(args.reference) != "sac":
        parser.error("the reference must be a SAC-family agent, which --set configures")
    tier = load_tiers(ROOT / "seeds.yaml")["dev"]
    args.seeds = list(tier[:DEFAULT_SEEDS]) if args.seeds is None else args.seeds
    if set(args.seeds) - set(tier) or len(set(args.seeds)) != len(args.seeds):
        parser.error(f"--seeds must be distinct dev seeds in [{tier.start}, {tier.stop - 1}]")
    if len(args.class_sizes) < 2 or min(args.class_sizes) < 1:
        parser.error("--class-sizes needs at least two classes of at least one drug each")
    shared = _parse_overrides(parser, args.set, args.quarters)
    variants = (args.reference, *args.comparator)
    overrides = per_variant_overrides(parser, shared, args.reference, args.set_reference, args.comparator, args.set_comparator, args.quarters)
    from ocmdp.agents.oc_sac import SACConfig

    configs = {}
    for v in variants:
        try:
            configs[v] = agent_config(v, args.quarters, overrides[v], args.condition)
        except ValueError as exc:
            parser.error(f"{v}: {exc}")
    args.out.mkdir(parents=True, exist_ok=True)
    git, fields = git_state(), platform_fields()
    matrix = None
    if args.instance:  # the instance's own class sizes and measured C, as train_agent.py's --instance gives them
        from instances import load

        data = load(args.instance)
        args.class_sizes, matrix = list(data.class_sizes), tuple(tuple(float(v) for v in row) for row in data.cross_resistance)
    sizes = tuple(args.class_sizes)
    launch_id = f"comparators_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    jobs = [(variants, s, seed, args.quarters, args.episodes, overrides, tier.start, sizes, args.condition, matrix) for s in args.sigmas for seed in args.seeds]
    gamma = SACConfig(**{"total_quarters": args.quarters, **shared}).gamma
    with ProcessPoolExecutor(args.workers) as pool:
        reference_futures = [pool.submit(evaluate_references, (s, args.episodes, tier.start, sizes, gamma, matrix)) for s in args.sigmas]
        runs = [run for pair in pool.map(train_pair, jobs) for run in pair]
        baselines = {r["sigma"]: r["baselines"] for r in (f.result() for f in reference_futures)}
    for run in runs:
        run["checkpoints"] = write_checkpoints(args.out, "dev", launch_id, run)
    toy = make_env(0.0, class_sizes=sizes, matrix=matrix).unwrapped
    report = {
        "launch_id": launch_id, "tier": "dev", "condition": args.condition, "variants": {v: COMPARATORS[v] for v in variants},
        "families": {v: family(v) for v in variants},
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "git": git,
        "platform_fingerprint": fields["platform_fingerprint"], "backend": {"name": "local", "platform": platform.platform(), "workers": args.workers},
        "evaluation_episode_seeds": [tier.start + e + 10_000 for e in range(args.episodes)],
        "instance": {k: v for k, v in asdict(toy.config).items() if k != "resistance_noise"},
        "class_structure": {"class_sizes": list(sizes), "imbalance_kl_nats": imbalance_kl(sizes), "data_instance": args.instance},
        "sac_config": {v: asdict(configs[v]) for v in variants if family(v) == "sac"},
        "agent_config": {v: asdict(configs[v]) for v in variants},
        "runs": runs,
        "baselines": {str(s): baselines[s] for s in args.sigmas},
        "summary": {str(s): summarise(runs, baselines[s], s, variants) for s in args.sigmas},
    }  # fmt: skip
    path = args.out / f"{launch_id}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    for s in args.sigmas:
        summary = report["summary"][str(s)]
        print(f"\nClass sizes {list(sizes)}, condition {args.condition}, noise {s}: expected failure rate on {args.episodes} dev-tier episodes")
        for name, b in summary["baselines"].items():
            print(f"  {name:30} {b['mean']:.4f} {_interval(b['ci95'])}")
        for v in variants:
            row = summary[v]
            if "mean" not in row:
                print(f"  {v:30} every run diverged ({row['diverged']}/{row['runs']})")
                continue
            print(f"  {v:30} {row['mean']:.4f} {_interval(row['ci95'])} IQM {row['iqm']:.4f} learned {row['runs_learned']}/{row['runs']}"
                  f" diverged {row['diverged']} argmax {row['argmax_mean']:.4f} {_interval(row['argmax_ci95'])}"
                  f" within-class policy entropy {row['policy_entropy']['within_class']:.3f} alpha {row['alpha_at_evaluation']:.2e}")  # fmt: skip
        for c in variants[1:]:
            d = summary[f"{c} minus {variants[0]} (paired by seed)"]
            if not d["n"]:
                print(f"  {c} - {variants[0]}: no seed with both runs finished")
                continue
            print(f"  {c} - {variants[0]}: {d['mean']:+.4f} {_interval(d['ci95'], '+')} IQM {d['iqm']:+.4f}"
                  f" P({c} fails less) {d[f'probability_{c}_fails_less']:.2f} lower on {d[f'seeds_where_{c}_fails_less']}/{d['n']};"
                  f" argmax {d['argmax']['mean']:+.4f} {_interval(d['argmax']['ci95'], '+')}")  # fmt: skip
    print(f"\nReport: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
