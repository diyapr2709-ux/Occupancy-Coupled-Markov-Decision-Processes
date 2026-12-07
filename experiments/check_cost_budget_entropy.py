"""Design 1's pre-training check: does a per-quarter treatment-cost budget make the optimum randomise, and what does
the entropy space's class-size tilt cost under it? A mean-field computation, no agent.

    python experiments/check_cost_budget_entropy.py --out runs/cost_budget_check

Runs only where the v3 environment patch is applied (ocmdp.envs.stewardship, ocmdp.theory.stewardship_mean_field): from
a scratch worktree, recorded in the output. The rule it is read under is in decisions/2026-12-06-oc-sac-improvement.md
("Design 1"). For each cost arm (L: class cost proportional to class size; S: proportional to 1 / class size; E: all
equal), each entropy space (mechanism, through the hard class map, and drug) and each temperature alpha of the protocol's
grid, a schedule of per-quarter drug shares minimises

    mean failure - (alpha / reward_scale) mean_t H_space(p_t) + rho sum_t max(0, cost_t - B)^2,

B the equal-cost budget (the mean class cost, 1 after normalisation), by Adam over softmax logits from several starts.
Every drug of a class costs the same, so tied drugs stay exchangeable. Reported per cell: the failure rate, the largest
per-quarter budget excess, and the shares' mean mechanism and drug entropy. Nothing here is a result.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

CLASS_SIZES = (8, 5, 4, 2, 1)
ALPHAS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)
REWARD_SCALE = 10.0
RHO = 1e3
STEPS = 1500
SEEDS = (0, 1, 2)
QUARTERS = 40


def class_costs(arm: str) -> np.ndarray:
    sizes = np.asarray(CLASS_SIZES, dtype=float)
    raw = {"L": sizes, "S": 1.0 / sizes, "E": np.ones_like(sizes)}[arm]
    return raw / raw.mean()


def entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


def solve(model, state, assignment: torch.Tensor, costs: torch.Tensor, budget: float, space: str, alpha: float) -> dict:
    """The best schedule over the starts for one (space, alpha), and what it costs and how much it mixes."""
    n_drugs = costs.shape[0]
    starts = [torch.zeros(QUARTERS, n_drugs, dtype=torch.float64)]
    starts += [torch.randn(QUARTERS, n_drugs, generator=torch.Generator().manual_seed(s), dtype=torch.float64) for s in SEEDS]
    best = None
    for start in starts:
        logits = start.clone().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.05)
        for _ in range(STEPS):
            p = torch.softmax(logits, -1)
            fails = model.simulate(p, state)[0]
            h = entropy(p @ assignment) if space == "mechanism" else entropy(p)
            excess = ((p * costs).sum(-1) - budget).clamp_min(0.0)
            loss = fails.mean() - (alpha / REWARD_SCALE) * h.mean() + RHO * (excess**2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = torch.softmax(logits, -1)
            fails = model.simulate(p, state)[0]
            excess = float(((p * costs).sum(-1) - budget).clamp_min(0.0).max())
            row = {"failure_rate": float(fails.mean()), "max_budget_excess": excess,
                   "mechanism_entropy": float(entropy(p @ assignment).mean()), "drug_entropy": float(entropy(p).mean()),
                   "objective": float(fails.mean() - (alpha / REWARD_SCALE) * (entropy(p @ assignment) if space == "mechanism" else entropy(p)).mean()
                                      + RHO * ((p * costs).sum(-1) - budget).clamp_min(0.0).pow(2).sum())}  # fmt: skip
        if best is None or row["objective"] < best["objective"]:
            best = row
    return best


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from ocmdp.envs.stewardship import StewardshipConfig, class_members, equal_cost_budget
    from ocmdp.theory.stewardship_mean_field import StewardshipMeanField

    torch.set_default_dtype(torch.float64)
    n_drugs = sum(CLASS_SIZES)
    assignment = torch.zeros(n_drugs, len(CLASS_SIZES))
    for k, members in enumerate(class_members(CLASS_SIZES)):
        assignment[list(members), k] = 1.0
    result = {"class_sizes": list(CLASS_SIZES), "alphas": list(ALPHAS), "rho": RHO, "steps": STEPS, "starts": ["uniform", *SEEDS], "arms": {}}
    for arm in ("L", "S", "E"):
        per_class = class_costs(arm)
        drug_cost = tuple(float(per_class[k]) for k, members in enumerate(class_members(CLASS_SIZES)) for _ in members)
        config = StewardshipConfig.from_class_sizes(CLASS_SIZES, horizon_quarters=QUARTERS, drug_cost=drug_cost, failure_cost=0.0)
        budget = equal_cost_budget(config, CLASS_SIZES)
        model = StewardshipMeanField(config)
        state = model.initial_state()
        costs = torch.tensor(drug_cost)
        cells = {f"{space} alpha {alpha}": solve(model, state, assignment, costs, budget, space, alpha) for space in ("mechanism", "drug") for alpha in ALPHAS}
        result["arms"][arm] = {"class_costs": per_class.tolist(), "budget": budget, "cells": cells}
    tree = Path(__import__("ocmdp").__file__).resolve().parents[1]
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tree, capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["git", "diff"], cwd=tree, capture_output=True).stdout
    result["code"] = {"tree_commit": git, "uncommitted_diff_sha256": hashlib.sha256(diff).hexdigest(),
                      "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}  # fmt: skip
    lines = ["Design 1 pre-training check (rule: decisions/2026-12-06-oc-sac-improvement.md); mean field, not a result",
             f"code: worktree commit {git}, uncommitted diff sha256 {result['code']['uncommitted_diff_sha256']}, script sha256 {result['code']['script_sha256']}"]  # fmt: skip
    for arm, a in result["arms"].items():
        lines.append(f"arm {arm}: class costs {np.round(a['class_costs'], 3).tolist()}, budget {a['budget']:.4f}")
        for alpha in ALPHAS:
            m, d = a["cells"][f"mechanism alpha {alpha}"], a["cells"][f"drug alpha {alpha}"]
            lines.append(f"  alpha {alpha}: mechanism space failure {m['failure_rate']:.5f} (excess {m['max_budget_excess']:.1e}, H_mech {m['mechanism_entropy']:.3f});"
                         f" drug space failure {d['failure_rate']:.5f} (excess {d['max_budget_excess']:.1e}, H_mech {d['mechanism_entropy']:.3f});"
                         f" drug minus mechanism {d['failure_rate'] - m['failure_rate']:+.5f}")  # fmt: skip
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    for suffix, body in ((".txt", text), (".json", json.dumps(result, indent=2))):
        path = args.out / f"cost_budget_check_{stamp}{suffix}"
        if path.exists():
            raise FileExistsError(path)
        path.write_text(body, encoding="utf-8", newline="\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
