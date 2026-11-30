"""Sampling one drug per quarter against applying the same distribution as that quarter's mix, on the mean-field dynamics.

    python experiments/sampling_vs_mixing.py --tier dev
    python experiments/sampling_vs_mixing.py --tier dev --horizon episodic --policy softmax --betas 0 5 20

The learned agents prescribe one drug for every patient of a quarter (ocmdp/agents/oc_sac.py), so a quarter's
realised share is one-hot and the policy's randomness enters the kernel instead of averaging out within the
quarter. For each cell this script measures the failure of a policy executed that way minus the failure of the
same policy applied as each quarter's mix. Each replicate is one seed of the tier, whose policy_rng stream draws
the drugs; the mixed counterpart is deterministic. Failure is the conditional estimator sum_j q_t,j F_j(r_t), with q_t
the policy's distribution at quarter t. It is unbiased for the expected failure because a quarter's draw cannot
move that quarter's resistance, and it removes the zero-mean noise of the draw itself. The raw estimator, the
drawn drug's failure, is reported beside it.

For a stationary interior mix, one-hot C and the long-run average, the script also prints the second-order
prediction

    dF = - sum_m q_m kappa_m b_m V_m lam / ((kappa_m q_m + delta_m)(1 - a_m lam)),
    V_m = q_m (1 - q_m) (1 - lam) / (1 + lam),   r*_m = kappa_m q_m / (kappa_m q_m + delta_m),
    a_m = 1 - delta_m - kappa_m q_m,             b_m = kappa_m (1 - r*_m),

where q_m is class m's mass. Pressure on m is an AR(1) process in lam driven by the class indicator of the
drawn drug, with variance V_m. Its covariance with resistance lowers mean resistance through the saturating
term kappa pi (1 - r). The delay shifts the whole pressure process in time, so it does not enter. Only class
masses do: the draw within a class changes no trajectory beyond rounding.

Policies:
  stationary  every quarter the same distribution: class masses from --masses (default proportional to class
              size, which is uniform over drugs), spread uniformly within each class.
  softmax     closed loop, q_j proportional to exp(-beta F_j(r_t)) at the quarter's resistance: a soft myopic
              policy. Its sampled and mixed trajectories visit different states. beta = 0 is uniform.

Horizons:
  long-run    stationary policy only: start at the mix's stationary state, burn in, then average.
  episodic    ToyConfig's start state (r0, uniform mu0, no pending prescribing, no per-episode jitter), the mean
              failure over --quarters quarters.

--instances runs several class structures in one launch, so a preregistered test is one run. The test tier needs
--prereg naming a committed preregistration, its approvals/<slug>.ok, a clean tree and an output folder directly under
runs/, checked as for every other experiment.
"""

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_agent import (PAIRED_DRUGS, ROOT, TIERS, check_seed_file, check_test_launch, check_test_out, cross_resistance, git_state,  # noqa: E402
                         launch_arguments, load_tiers, prereg_digest, record_launch)  # fmt: skip

REPORT_SCHEMA = 2  # 2 adds class_sizes to every cell and the tier and preregistration to the report


def class_masses(class_sizes: tuple[int, ...], masses: list[float] | None) -> np.ndarray:
    sizes = np.asarray(class_sizes, dtype=float)
    q = sizes / sizes.sum() if masses is None else np.asarray(masses, dtype=float)
    if q.shape != sizes.shape or (q <= 0).any() or not np.isclose(q.sum(), 1.0):
        raise ValueError(f"class masses must be {len(class_sizes)} positive numbers summing to 1, got {masses}")
    return q


def drug_mix(class_sizes: tuple[int, ...], q: np.ndarray) -> np.ndarray:
    """Spread each class's mass uniformly over its drugs, in the drug order of cross_resistance(class_sizes)."""
    return np.concatenate([np.full(n, m / n) for n, m in zip(class_sizes, q)])


def second_order_gap(q: np.ndarray, kappa: float, delta: float, lam: float) -> float:
    """Predicted long-run sampled-minus-mixed failure at interior class masses q, one-hot C, equal scalar rates."""
    r = kappa * q / (kappa * q + delta)
    a, b = 1.0 - delta - kappa * q, kappa * (1.0 - r)
    v = q * (1.0 - q) * (1.0 - lam) / (1.0 + lam)
    return float(-(q * kappa * b * v * lam / ((kappa * q + delta) * (1.0 - a * lam))).sum())


def _model(class_sizes, kappa, delta, lam, delay):
    from ocmdp.envs.toy import ToyConfig
    from ocmdp.theory.mean_field import MeanFieldModel

    return MeanFieldModel(ToyConfig(cross_resistance=cross_resistance(class_sizes), kappa=kappa, delta=delta, lam=lam, delay=delay))


def _draw(q: torch.Tensor, u: np.ndarray) -> torch.Tensor:
    """One drug per replicate by inverse CDF of q (R, A) at uniforms u (R,); returns the one-hot shares (R, A)."""
    cdf = torch.cumsum(q, -1)
    idx = (cdf < torch.from_numpy(u)[:, None]).sum(-1).clamp(max=q.shape[-1] - 1)
    return torch.nn.functional.one_hot(idx, q.shape[-1]).to(torch.float64)


def long_run(model, p: np.ndarray, seeds: list[int], burn_in: int, window: int) -> dict:
    """Stationary p sampled one drug per quarter against p as a mix, from p's stationary state."""
    from ocmdp.core.selection import failure_probability, stationary_resistance
    from ocmdp.eval.seeds import policy_rng
    from ocmdp.theory.mean_field import MeanFieldState

    pt = torch.from_numpy(p)
    r_star = torch.from_numpy(stationary_resistance(p @ model.C.numpy(), model.kappa.numpy(), model.delta.numpy()))
    start = MeanFieldState(r_star, pt.clone(), tuple(pt.clone() for _ in range(model.config.delay)))
    total = burn_in + window
    draws = np.stack([policy_rng(s).choice(len(p), size=total, p=p) for s in seeds])
    sampled = torch.nn.functional.one_hot(torch.from_numpy(draws), len(p)).to(torch.float64)
    mixed = pt.expand(1, total, -1)
    fail_s, rs_s, _ = model.simulate(sampled, start)
    fail_m, rs_m, _ = model.simulate(mixed, start)
    cond_s = (pt * failure_probability(rs_s[..., :-1, :], model.C)).sum(-1)[:, burn_in:].mean(-1)
    cond_m = (pt * failure_probability(rs_m[..., :-1, :], model.C)).sum(-1)[:, burn_in:].mean(-1)
    raw_s = fail_s[:, burn_in:].mean(-1)
    return {"conditional": (cond_s - cond_m).numpy(), "raw": (raw_s - fail_m[:, burn_in:].mean(-1)).numpy(),
            "mixed_failure": float(cond_m[0])}  # fmt: skip


def episodic(model, policy, seeds: list[int], quarters: int) -> dict:
    """A policy (resistance (B, M) -> distribution (B, A)) sampled against applied as a mix, from ToyConfig's start."""
    from ocmdp.core.selection import failure_probability
    from ocmdp.eval.seeds import policy_rng

    uniforms = np.stack([policy_rng(s).random(quarters) for s in seeds])  # (R, Q)
    s_state, m_state = model.initial_state(), model.initial_state()
    r_s = s_state.resistance.expand(len(seeds), -1)
    r_m = m_state.resistance.expand(1, -1)
    cond_s, raw_s, cond_m = [], [], []
    for t in range(quarters):
        q_s, q_m = policy(r_s), policy(r_m)
        share = _draw(q_s, uniforms[:, t])
        f_s = failure_probability(r_s, model.C)
        cond_s.append((q_s * f_s).sum(-1))
        raw_s.append((share * f_s).sum(-1))
        cond_m.append((q_m * failure_probability(r_m, model.C)).sum(-1))
        _, rs, s_state = model.simulate(share[:, None, :], s_state)
        r_s = rs[:, -1, :]
        _, rs, m_state = model.simulate(q_m[:, None, :], m_state)
        r_m = rs[:, -1, :]
    cond_s, raw_s, cond_m = (torch.stack(x, -1).mean(-1) for x in (cond_s, raw_s, cond_m))
    return {"conditional": (cond_s - cond_m).numpy(), "raw": (raw_s - cond_m).numpy(), "mixed_failure": float(cond_m[0])}


def stationary_policy(p: np.ndarray):
    pt = torch.from_numpy(p)
    return lambda r: pt.expand(r.shape[0], -1)


def softmax_policy(model, beta: float):
    from ocmdp.core.selection import failure_probability

    return lambda r: torch.softmax(-beta * failure_probability(r, model.C), -1)


def parse_instance(text: str) -> tuple[int, ...]:
    """'5,3,2,1' -> (5, 3, 2, 1): drugs per mechanism class, each at least one."""
    sizes = tuple(int(part) for part in text.split(","))
    if len(sizes) < 2 or min(sizes) < 1:
        raise ValueError(f"an instance needs at least two classes of at least one drug, got {text!r}")
    return sizes


def run_cell(args: argparse.Namespace, seeds: list[int], sizes: tuple[int, ...], kappa: float, delta: float, lam: float, delay: int,
             beta: float | None) -> dict:  # fmt: skip
    from ocmdp.eval.vv import aggregate

    model = _model(sizes, kappa, delta, lam, delay)
    q = class_masses(sizes, args.masses)
    p = drug_mix(sizes, q)
    if args.horizon == "long-run":
        out = long_run(model, p, seeds, args.burn_in, args.window)
        prediction = second_order_gap(q, kappa, delta, lam)
    else:
        policy = stationary_policy(p) if args.policy == "stationary" else softmax_policy(model, beta)
        out = episodic(model, policy, seeds, args.quarters)
        prediction = None
    return {"class_sizes": list(sizes), "kappa": kappa, "delta": delta, "lam": lam, "delay": delay, "beta": beta, "prediction": prediction,
            "mixed_failure": out["mixed_failure"], "gap_conditional": aggregate(out["conditional"]), "gap_raw": aggregate(out["raw"]),
            "gap_conditional_values": out["conditional"].tolist()}  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=TIERS, required=True, help="seed tier of the policy's draws")
    parser.add_argument("--prereg", type=Path, help="preregistration this run belongs to; required for --tier test")
    parser.add_argument("--platform", help="label for the account or machine the run is on, not a personal name; required for val and test")
    sizes_group = parser.add_mutually_exclusive_group()
    sizes_group.add_argument("--class-sizes", type=int, nargs="+", metavar="N", help=f"drugs per mechanism class (default {list(PAIRED_DRUGS)})")
    sizes_group.add_argument("--instances", nargs="+", metavar="N,N,...", help="several class structures, each comma-separated")
    parser.add_argument("--masses", type=float, nargs="+", help="stationary class masses (default proportional to class size)")
    parser.add_argument("--kappas", type=float, nargs="+", default=[0.1])
    parser.add_argument("--deltas", type=float, nargs="+", default=[0.05])
    parser.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.3, 0.6, 0.8, 0.95])
    parser.add_argument("--delays", type=int, nargs="+", default=[1])
    parser.add_argument("--policy", choices=("stationary", "softmax"), default="stationary")
    parser.add_argument("--betas", type=float, nargs="+", help="softmax inverse temperatures (softmax policy only)")
    parser.add_argument("--horizon", choices=("long-run", "episodic"), default="long-run")
    parser.add_argument("--burn-in", type=int, default=2000, help="quarters discarded (long-run)")
    parser.add_argument("--window", type=int, default=40000, help="quarters averaged (long-run)")
    parser.add_argument("--quarters", type=int, default=40, help="episode length (episodic)")
    parser.add_argument("--replicates", type=int, default=20, help="the first seeds of the tier, one per replicate")
    parser.add_argument("--seeds-file", type=Path, default=ROOT / "seeds.yaml", help="tier definitions")
    parser.add_argument("--out", type=Path, default=Path("runs/sampling"))
    args = parser.parse_args()
    try:
        tier = load_tiers(args.seeds_file)[args.tier]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    check_seed_file(parser, args.tier, tier, args.seeds_file)
    if not 2 <= args.replicates <= len(tier):
        parser.error(f"--replicates must lie in [2, {len(tier)}]")
    if args.policy == "softmax":
        if args.horizon != "episodic":
            parser.error("the softmax policy is closed loop and has no stationary state: use --horizon episodic")
        if not args.betas or any(not 0.0 <= b < np.inf for b in args.betas):
            parser.error("--policy softmax needs --betas, each finite and non-negative")
    elif args.betas:
        parser.error("--betas applies to --policy softmax only")
    if args.horizon == "long-run" and (args.burn_in < 0 or args.window < 1):
        parser.error("need --burn-in >= 0 and --window >= 1")
    if args.horizon == "episodic" and args.quarters < 1:
        parser.error("need --quarters >= 1")
    if min(args.delays) < 0 or any(not 0.0 <= lam < 1.0 for lam in args.lams):
        parser.error("delays must be non-negative and lams in [0, 1)")
    try:
        instances = [parse_instance(t) for t in args.instances] if args.instances else [tuple(args.class_sizes or PAIRED_DRUGS)]
        for sizes in instances:
            class_masses(sizes, args.masses)
    except ValueError as exc:
        parser.error(str(exc))
    if len(set(instances)) != len(instances):
        parser.error("--instances must be distinct")
    if args.tier != "dev" and not args.platform:
        parser.error(f"--tier {args.tier} needs --platform naming the account or machine the run is on")
    torch.set_num_threads(1)

    seeds = list(tier[: args.replicates])
    git = git_state()
    prereg_slug = check_test_launch(parser, args.prereg, git, args.out, args.platform) if args.tier == "test" else None
    if args.tier == "test":
        check_test_out(parser, args.out)
    prereg_sha256 = prereg_digest(args.prereg)
    launch_id = f"sampling_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    launch_args = launch_arguments(args)
    record_launch(args.out, launch_id, launch_args, git, "local", prereg_slug, prereg_sha256)
    grid = itertools.product(instances, args.kappas, args.deltas, args.lams, args.delays, args.betas or [None])
    cells = [run_cell(args, seeds, sizes, k, d, lam, delay, beta) for sizes, k, d, lam, delay, beta in grid]
    report = {"report_schema": REPORT_SCHEMA, "launch_id": launch_id, "tier": args.tier, "platform": args.platform, "prereg_slug": prereg_slug,
              "prereg_sha256": prereg_sha256, "args": launch_args, "git": git, "policy_seeds": seeds, "cells": cells}  # fmt: skip
    path = args.out / f"{launch_id}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")

    print(f"{args.policy} policy, {args.horizon}, {len(seeds)} {args.tier}-tier replicates")
    print(f"  {'classes':>20} {'kappa':>5} {'delta':>5} {'lam':>5} {'delay':>5} {'beta':>5}   sampled - mixed, conditional (95% interval)   prediction")
    for c in cells:
        g = c["gap_conditional"]
        pred = "" if c["prediction"] is None else f"{c['prediction']:+.3e}"
        beta = "" if c["beta"] is None else c["beta"]
        classes = ",".join(map(str, c["class_sizes"]))
        print(f"  {classes:>20} {c['kappa']:>5} {c['delta']:>5} {c['lam']:>5} {c['delay']:>5} {beta:>5}   {g['mean']:+.3e} ± {g['ci95']:.1e}   {pred}")
    print(f"\nReport: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
