"""Robust pre-training predictor: does mechanism entropy buy worst-case protection that drug entropy does not?

    python experiments/predict_robust_gap.py --class-sizes 8 5 4 2 1
    python experiments/predict_robust_gap.py --class-sizes 5 4 3 3 3 2 2 1 1

For one class structure, the script solves the soft-optimal open-loop schedule on the nominal
mean-field kernel for every temperature in the protocol grid and both entropy spaces (class
entropy, which OC-SAC maximises, and drug entropy, which SAC maximises; with interchangeable
drugs the two differ by the bonus alpha * sum_j q_j log n_j, as in predict_entropy_gap.py),
then evaluates each schedule on a scenario family fixed in a JSON cell file:

    E_mech          one mechanism's acquisition rate multiplied by a fixed factor, or an
                    importation pulse into one mechanism at a fixed quarter;
    E_drug          within-class heterogeneity of the on-mechanism coefficient;
    coarsened_map   the class-entropy objective computed on merged classes while the
                    kernel keeps the true map, evaluated on E_mech plus the nominal kernel.

Per structure and family it reports the worst-scenario and scenario-mean failure of every
schedule, the predicted tuned gap min_alpha J_class - min_alpha J_drug with both argmins, the
gates P1 (the robust mixed optimum has class entropy above a tolerance), P2 (class entropy's
best alpha beats alpha 0 by more than m) and P3 (class entropy's best alpha beats drug
entropy's best alpha by more than m), and V_rand - V_det, the robust value of the best mixed
schedule minus that of the best one-drug-per-quarter schedule. Everything is written as JSON
under runs/predict/ with the script's and the cell file's SHA-256 and the git state inside.

Three known gaps, each a way the prediction can miss: the schedules are open loop, so this is
the no-information end of a closed-loop agent that would react to a shock once it shows in
the observation; the schedules are mixed per quarter while the agents sample one drug per
quarter; one alpha serves every quarter while a learned agent's temperature target is one
constraint over states. Also disclosed: the robust mixed and deterministic optima are found
by local optimisers and are lower bounds on their true optima, so V_rand - V_det may
overstate the value of randomisation.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from train_agent import ENV_KWARGS, ROOT, cross_resistance, git_state

from ocmdp.core.selection import failure_probability, resistance_step

SPACES = ("class", "drug")
READINGS = ("uniform", "adversarial", "favourable")
DEFAULT_CELLS = Path("experiments") / "cells" / "2026-12-05-robust-scenarios.json"
TINY = 1e-300  # keeps 0 log 0 = 0 inside entropies


@dataclass(frozen=True)
class Nominal:
    """Line B's kernel for one class structure, as the mean-field model builds it."""

    class_sizes: tuple[int, ...]
    C: torch.Tensor  # (A, M)
    kappa: torch.Tensor  # (M,)
    delta: torch.Tensor  # (M,)
    r0: torch.Tensor  # (M,)
    mu0: torch.Tensor  # (A,)
    lam: float
    delay: int
    horizon: int
    gamma: float
    reward_scale: float

    @property
    def n_drugs(self) -> int:
        return self.C.shape[0]

    @property
    def n_classes(self) -> int:
        return len(self.class_sizes)

    @property
    def owner(self) -> torch.Tensor:
        """Class of each drug, in listed order."""
        return torch.repeat_interleave(torch.arange(self.n_classes), torch.tensor(self.class_sizes))

    @property
    def classes(self) -> list[tuple[int, ...]]:
        return [tuple(int(d) for d in torch.nonzero(self.owner == c).flatten()) for c in range(self.n_classes)]

    def assignment(self, reading: str) -> torch.Tensor:
        """(K, A) map from class masses to a drug schedule: uniform within class, or all on the first or last drug."""
        if reading not in READINGS:
            raise ValueError(f"reading must be one of {READINGS}, got {reading!r}")
        out = torch.zeros(self.n_classes, self.n_drugs, dtype=torch.float64)
        for c, members in enumerate(self.classes):
            if reading == "uniform":
                out[c, list(members)] = 1.0 / len(members)
            else:
                out[c, members[0] if reading == "adversarial" else members[-1]] = 1.0
        return out


@dataclass(frozen=True)
class Kernel:
    """A scenario family stacked on a leading axis: C (S, A, M), kappa (S, M) and an additive carriage pulse (S, Q, M)."""

    names: tuple[str, ...]
    C: torch.Tensor
    kappa: torch.Tensor
    pulse: torch.Tensor

    def __len__(self) -> int:
        return len(self.names)

    @staticmethod
    def stack(*kernels: "Kernel") -> "Kernel":
        return Kernel(
            tuple(n for k in kernels for n in k.names),
            torch.cat([k.C for k in kernels]),
            torch.cat([k.kappa for k in kernels]),
            torch.cat([k.pulse for k in kernels]),
        )


def load_cells(path: Path) -> tuple[dict, str]:
    """The cell file's content and its SHA-256, after the checks a run would otherwise have to trust."""
    raw = path.read_bytes()
    cells = json.loads(raw.decode("utf-8"))
    if cells.get("schema") != 1:
        raise ValueError(f"{path} has schema {cells.get('schema')!r}, this script reads 1")
    if cells["margin_m"] <= 0 or min(cells["alphas"]) < 0 or len(set(cells["alphas"])) != len(cells["alphas"]):
        raise ValueError(f"{path}: need margin_m > 0 and distinct alphas >= 0")
    if tuple(cells["entropy_spaces"]) != SPACES:
        raise ValueError(f"{path}: entropy spaces must be {SPACES}")
    for pulse in cells["families"]["E_mech"]["importation_pulses"]:
        if not 0 <= pulse["quarter_index"] < cells["nominal"]["horizon_quarters"] or not 0 < pulse["delta_r"] <= 1:
            raise ValueError(f"{path}: pulse {pulse} is outside the horizon or not a carriage increment in (0, 1]")
    if any(not 0 < s < 1 for s in cells["families"]["E_drug"]["spreads"]):
        raise ValueError(f"{path}: spreads must lie in (0, 1)")
    if any(f <= 0 for f in cells["families"]["E_mech"]["kappa_factors"]):
        raise ValueError(f"{path}: kappa factors must be positive")
    return cells, hashlib.sha256(raw).hexdigest()


def structure_role(cells: dict, class_sizes: tuple[int, ...]) -> str:
    """dev or prediction, as the cell file lists the structure; anything else is refused."""
    for role, listed in cells["structures"].items():
        if list(class_sizes) in [list(s) for s in listed]:
            return role
    raise ValueError(f"class sizes {list(class_sizes)} are not listed in the cell file's structures")


def build_nominal(class_sizes: tuple[int, ...], cells: dict, horizon: int | None = None) -> Nominal:
    """The mean-field model's kernel for the structure, checked against the values the cell file fixes."""
    from ocmdp.envs.toy import ToyConfig
    from ocmdp.theory.mean_field import MeanFieldModel

    kwargs = dict(ENV_KWARGS)
    if horizon is not None:
        kwargs["horizon_quarters"] = horizon
    model = MeanFieldModel(ToyConfig(cross_resistance=cross_resistance(class_sizes), **kwargs))
    nominal = Nominal(
        tuple(int(n) for n in class_sizes), model.C, model.kappa, model.delta, model.r0, model.mu0, float(model.lam),
        int(model.config.delay), int(model.config.horizon_quarters), float(cells["nominal"]["gamma"]), float(cells["nominal"]["reward_scale"]),
    )  # fmt: skip
    fixed = cells["nominal"]
    found = {"kappa": nominal.kappa, "delta": nominal.delta, "r0": nominal.r0}
    for name, value in found.items():
        if not torch.allclose(value, torch.full_like(value, float(fixed[name]))):
            raise ValueError(f"the model's {name} {value.tolist()} is not the cell file's {fixed[name]}")
    if nominal.lam != fixed["lam"] or nominal.delay != fixed["delay"] or (horizon is None and nominal.horizon != fixed["horizon_quarters"]):
        raise ValueError("the model's lam, delay or horizon is not the cell file's")
    return nominal


def nominal_kernel(nominal: Nominal) -> Kernel:
    return Kernel(("nominal",), nominal.C[None], nominal.kappa[None], torch.zeros(1, nominal.horizon, nominal.n_classes, dtype=torch.float64))


def mechanism_family(nominal: Nominal, cells: dict) -> Kernel:
    """E_mech: per mechanism class, each kappa factor and each importation pulse of the cell file."""
    spec = cells["families"]["E_mech"]
    names, C, kappa, pulse = [], [], [], []
    for j in range(nominal.n_classes):
        for factor in spec["kappa_factors"]:
            k = nominal.kappa.clone()
            k[j] = k[j] * factor
            names.append(f"kappa_x{factor:g}/class_{j}")
            C.append(nominal.C)
            kappa.append(k)
            pulse.append(torch.zeros(nominal.horizon, nominal.n_classes, dtype=torch.float64))
        for p in spec["importation_pulses"]:
            if p["quarter_index"] >= nominal.horizon:
                raise ValueError(f"pulse quarter {p['quarter_index']} lies beyond a horizon of {nominal.horizon} quarters")
            shock = torch.zeros(nominal.horizon, nominal.n_classes, dtype=torch.float64)
            shock[p["quarter_index"], j] = p["delta_r"]
            names.append(f"pulse_{p['delta_r']:.2f}_q{p['quarter_index']}/class_{j}")
            C.append(nominal.C)
            kappa.append(nominal.kappa)
            pulse.append(shock)
    return Kernel(tuple(names), torch.stack(C), torch.stack(kappa), torch.stack(pulse))


def heterogeneous_coefficients(nominal: Nominal, spread: float, classes: tuple[int, ...]) -> torch.Tensor:
    """C with drug k of each listed class (size n >= 2) at on-mechanism coefficient 1 - spread * k / (n - 1)."""
    C = nominal.C.clone()
    for c in classes:
        members = nominal.classes[c]
        if len(members) < 2:
            continue
        for k, drug in enumerate(members):
            C[drug, c] = 1.0 - spread * k / (len(members) - 1)
    return C


def drug_family(nominal: Nominal, cells: dict) -> Kernel:
    """E_drug: within-class spread of the on-mechanism coefficient, in every multi-drug class or in each alone."""
    spec = cells["families"]["E_drug"]
    multi = tuple(c for c, n in enumerate(nominal.class_sizes) if n >= 2)
    if not multi:
        raise ValueError("E_drug needs a class of at least two drugs")
    names, C = [], []
    for spread in spec["spreads"]:
        if "all" in spec["scopes"]:
            names.append(f"spread_{spread:g}/all")
            C.append(heterogeneous_coefficients(nominal, spread, multi))
        if "each" in spec["scopes"]:
            for c in multi:
                names.append(f"spread_{spread:g}/class_{c}")
                C.append(heterogeneous_coefficients(nominal, spread, (c,)))
    S = len(names)
    return Kernel(tuple(names), torch.stack(C), nominal.kappa[None].expand(S, -1).clone(), torch.zeros(S, nominal.horizon, nominal.n_classes, dtype=torch.float64))


def merge_matrix(nominal: Nominal, rule: str) -> torch.Tensor:
    """(G, K) group membership of the true classes for one coarsening rule of the cell file."""
    K = nominal.n_classes
    if rule == "adjacent-pairs":
        groups = [tuple(range(i, min(i + 2, K))) for i in range(0, K, 2)]
    elif rule == "two-largest":
        groups = [tuple(range(min(2, K)))] + [(c,) for c in range(2, K)]
    else:
        raise ValueError(f"unknown coarsening rule {rule!r}")
    M = torch.zeros(len(groups), K, dtype=torch.float64)
    for g, members in enumerate(groups):
        M[g, list(members)] = 1.0
    return M


def simulate(nominal: Nominal, kernel: Kernel, schedule: torch.Tensor) -> torch.Tensor:
    """Expected failure per quarter, (S, ..., Q), of drug schedules (..., Q, A) under every scenario of the kernel.

    The same recursion as MeanFieldModel.simulate, through the environment's own selection
    functions, with kappa, C and the carriage pulse carrying a scenario axis in front.
    """
    schedule = torch.as_tensor(schedule, dtype=torch.float64)
    if schedule.shape[-1] != nominal.n_drugs or schedule.shape[-2] != nominal.horizon:
        raise ValueError(f"schedule must have shape (..., {nominal.horizon}, {nominal.n_drugs}), got {tuple(schedule.shape)}")
    if (schedule < 0).any() or not torch.allclose(schedule.sum(-1), torch.ones((), dtype=torch.float64), atol=1e-6):
        raise ValueError("every quarter of the schedule must be a distribution over drugs")
    S, batch = len(kernel), schedule.shape[:-2]
    lead = (S,) + (1,) * len(batch)
    C, kappa = kernel.C.reshape(*lead, *kernel.C.shape[1:]), kernel.kappa.reshape(*lead, -1)
    r = nominal.r0.expand(S, *batch, -1)
    mu = nominal.mu0.expand(*batch, -1)
    pending, fails = [], []
    for q in range(nominal.horizon):
        r = (r + kernel.pulse[:, q].reshape(*lead, -1)).clamp(max=1.0)
        p = schedule[..., q, :]
        fails.append((p * failure_probability(r, C)).sum(-1))
        pending.append(p)
        if len(pending) > nominal.delay:
            mu = nominal.lam * mu + (1.0 - nominal.lam) * pending.pop(0)
        pressure = (mu.unsqueeze(-2) @ C).squeeze(-2)
        r = resistance_step(r, pressure, kappa, nominal.delta)
    return torch.stack(fails, -1)


def scenario_failures(nominal: Nominal, kernel: Kernel, schedule: torch.Tensor) -> torch.Tensor:
    """Undiscounted failure rate per scenario, (S, ...), of drug schedules (..., Q, A)."""
    with torch.no_grad():
        return simulate(nominal, kernel, schedule).mean(-1)


def class_entropy(masses: torch.Tensor) -> torch.Tensor:
    return -(masses * masses.clamp_min(TINY).log()).sum(-1)


def rotation_start(nominal: Nominal) -> torch.Tensor:
    """The best nominal rotation's class masses, (Q, K), the frozen predictor's informed start."""
    from ocmdp.baselines.oracle import best_rotation
    from ocmdp.envs.toy import ToyConfig
    from ocmdp.theory.mean_field import MeanFieldModel

    model = MeanFieldModel(ToyConfig(cross_resistance=cross_resistance(nominal.class_sizes), horizon_quarters=nominal.horizon, **ENV_KWARGS))
    rotation, _, _ = best_rotation(model, model.initial_state(), nominal.classes, nominal.horizon)
    return torch.stack([torch.from_numpy(rotation[:, list(c)].sum(-1)) for c in nominal.classes], -1)


def starts(informed: torch.Tensor, n_random: int, seed: int) -> torch.Tensor:
    """(R, Q, D) logits: uniform, the informed start and n_random standard normal draws."""
    generator = torch.Generator().manual_seed(seed)
    return torch.cat([
        torch.zeros_like(informed)[None],
        informed.clamp_min(1e-6).log()[None],
        torch.randn(n_random, *informed.shape, generator=generator, dtype=torch.float64),
    ])  # fmt: skip


def soft_optimal_schedules(nominal: Nominal, problems: list[dict], steps: int, n_random: int, seed: int, lr: float = 0.05) -> list[dict]:
    """Best open-loop class masses for each problem {"space", "alpha", "merge"}, all solved in one Adam batch.

    The objective per problem is sum_q gamma^q (alpha * H_q - reward_scale * failure_q) with
    H the class entropy (over merged groups when "merge" names a coarsening) or the drug
    entropy H(q) + sum_j q_j log n_j; a uniform split inside each class is assumed, as in
    predict_entropy_gap.py.
    """
    K, Q = nominal.n_classes, nominal.horizon
    P = len(problems)
    alpha = torch.tensor([p["alpha"] for p in problems], dtype=torch.float64)
    sizes = torch.tensor(nominal.class_sizes, dtype=torch.float64)
    bonus = torch.stack([sizes.log() if p["space"] == "drug" else torch.zeros(K, dtype=torch.float64) for p in problems])
    groups = torch.zeros(P, K, K, dtype=torch.float64)
    for i, p in enumerate(problems):
        if p["space"] not in SPACES or (p["merge"] is not None and p["space"] != "class"):
            raise ValueError(f"problem {p} names an unknown space or a merge for drug entropy")
        M = torch.eye(K, dtype=torch.float64) if p["merge"] is None else merge_matrix(nominal, p["merge"])
        groups[i, : M.shape[0]] = M
    uniform = nominal.assignment("uniform")
    kernel = nominal_kernel(nominal)
    discount = nominal.gamma ** torch.arange(Q, dtype=torch.float64)

    def objective(logits: torch.Tensor) -> torch.Tensor:
        masses = torch.softmax(logits, -1)  # (P, R, Q, K)
        failure = simulate(nominal, kernel, masses @ uniform)[0]
        grouped = torch.einsum("pgk,prqk->prqg", groups, masses)
        entropy = class_entropy(grouped) + (masses * bonus[:, None, None, :]).sum(-1)
        return ((alpha[:, None, None] * entropy - nominal.reward_scale * failure) * discount).sum(-1)  # (P, R)

    logits = starts(rotation_start(nominal), n_random, seed)[None].expand(P, -1, -1, -1).clone().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=lr)
    best_value = torch.full((P,), -float("inf"), dtype=torch.float64)
    best_logits = logits.detach()[:, 0].clone()
    for step in range(steps + 1):
        value = objective(logits)
        finite = torch.nan_to_num(value.detach(), nan=-float("inf"))
        i = finite.argmax(-1)
        improved = finite[torch.arange(P), i] > best_value
        best_value = torch.where(improved, finite[torch.arange(P), i], best_value)
        best_logits[improved] = logits.detach()[torch.arange(P), i][improved]
        if step < steps:
            opt.zero_grad()
            (-value.sum()).backward()
            opt.step()
    out = []
    with torch.no_grad():
        masses = torch.softmax(best_logits, -1)
        nominal_failure = simulate(nominal, kernel, masses @ uniform)[0].mean(-1)
    for i, p in enumerate(problems):
        out.append({
            **p,
            "soft_return": float(best_value[i]),
            "nominal_failure": float(nominal_failure[i]),
            "mean_class_entropy": float(class_entropy(masses[i]).mean()),
            "mean_mass_by_class": masses[i].mean(0).tolist(),
            "masses": masses[i],
        })  # fmt: skip
    return out


def robust_mixed_schedule(nominal: Nominal, kernel: Kernel, steps: int, n_random: int, seed: int, lr: float = 0.05,
                          extra_starts: tuple[torch.Tensor, ...] = ()) -> dict:  # fmt: skip
    """Drug-level open-loop schedule with the lowest worst-scenario failure found by Adam from several starts.

    Starts are uniform, the best nominal rotation, n_random normal draws and the logits of any
    extra drug schedules given (the deterministic optimum, on the second pass).
    """
    informed = rotation_start(nominal) @ nominal.assignment("uniform")
    extra = [schedule.clamp_min(1e-6).log()[None] for schedule in extra_starts]
    logits = torch.cat([starts(informed, n_random, seed), *extra]).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=lr)
    best = (float("inf"), logits.detach()[0].clone())
    for step in range(steps + 1):
        worst = simulate(nominal, kernel, torch.softmax(logits, -1)).mean(-1).amax(0)  # (R,)
        finite = torch.nan_to_num(worst.detach(), nan=float("inf"))
        i = int(finite.argmin())
        if finite[i].item() < best[0]:
            best = (finite[i].item(), logits.detach()[i].clone())
        if step < steps:
            opt.zero_grad()
            worst.sum().backward()
            opt.step()
    return describe_schedule(nominal, kernel, torch.softmax(best[1], -1))


def describe_schedule(nominal: Nominal, kernel: Kernel, schedule: torch.Tensor) -> dict:
    """Worst, mean and per-scenario failure of one drug schedule (Q, A), with its class marginal's statistics."""
    per_scenario = scenario_failures(nominal, kernel, schedule)
    marginal = schedule @ nominal.assignment("uniform").T.gt(0).to(torch.float64)
    return {
        "worst": float(per_scenario.max()),
        "worst_scenario": kernel.names[int(per_scenario.argmax())],
        "mean": float(per_scenario.mean()),
        "nominal_failure": float(scenario_failures(nominal, nominal_kernel(nominal), schedule)[0]),
        "per_scenario": per_scenario.tolist(),
        "mean_class_entropy": float(class_entropy(marginal).mean()),
        "mean_drug_entropy": float(class_entropy(schedule).mean()),
        "mean_mass_by_class": marginal.mean(0).tolist(),
        "schedule": schedule.tolist(),
    }


def best_deterministic_schedule(nominal: Nominal, kernel: Kernel, informed: list[torch.Tensor], n_random: int, seed: int, max_sweeps: int) -> dict:
    """One drug per quarter with the lowest worst-scenario failure found by coordinate descent over quarters."""
    Q, A = nominal.horizon, nominal.n_drugs
    generator = torch.Generator().manual_seed(seed)
    choices = [c.clone() for c in informed] + [torch.randint(A, (Q,), generator=generator) for _ in range(n_random)]
    eye = torch.eye(A, dtype=torch.float64)
    best = (float("inf"), None, 0)
    for choice in choices:
        value = float(scenario_failures(nominal, kernel, eye[choice]).max())
        for sweep in range(max_sweeps):
            improved = False
            for q in range(Q):
                candidates = choice[None].repeat(A, 1)
                candidates[:, q] = torch.arange(A)
                worst = scenario_failures(nominal, kernel, eye[candidates]).amax(0)  # (A,)
                a = int(worst.argmin())
                if worst[a].item() < value - 1e-12:
                    choice[q], value, improved = a, worst[a].item(), True
            if not improved:
                break
        if value < best[0]:
            best = (value, choice.clone(), sweep + 1)
    out = describe_schedule(nominal, kernel, eye[best[1]])
    out["drug_per_quarter"] = best[1].tolist()
    out["sweeps"] = best[2]
    return out


def evaluate_space(nominal: Nominal, kernel: Kernel, solved: list[dict], readings: tuple[str, ...]) -> dict:
    """Per alpha and within-class reading: worst, mean and per-scenario failure of the solved schedules."""
    out = {}
    for s in solved:
        entry = {"nominal_failure": s["nominal_failure"], "mean_class_entropy": s["mean_class_entropy"], "mean_mass_by_class": s["mean_mass_by_class"]}
        for reading in readings:
            per_scenario = scenario_failures(nominal, kernel, s["masses"] @ nominal.assignment(reading))
            evaluated = {"worst": float(per_scenario.max()), "worst_scenario": kernel.names[int(per_scenario.argmax())], "mean": float(per_scenario.mean()), "per_scenario": per_scenario.tolist()}
            if readings == ("uniform",):
                entry.update(evaluated)
            else:
                entry[reading] = evaluated
        out[f"{s['alpha']:g}"] = entry
    return out


def gates(per_alpha: dict, robust_mixed: dict, robust_deterministic: dict, cells: dict) -> dict:
    """P1, P2, P3 and V_rand - V_det from the per-alpha table {"class": {alpha: {"worst", "mean"}}, "drug": {...}}.

    Evaluated on the worst-scenario metric and repeated on the scenario mean. P2 and P3 use the
    cell file's margin; P1 its entropy tolerance; the randomisation value its threshold.
    """
    m, tolerance, threshold = cells["margin_m"], cells["gates"]["entropy_tolerance_nats"], cells["gates"]["randomisation_value_threshold"]
    # the robust optimum is whichever search did better; a deterministic schedule has zero per-quarter class entropy
    mixed_is_best = robust_mixed["worst"] < robust_deterministic["worst"]
    robust_entropy = robust_mixed["mean_class_entropy"] if mixed_is_best else 0.0
    out = {"P1": robust_entropy > tolerance, "robust_optimum": "mixed" if mixed_is_best else "deterministic",
           "robust_optimum_mean_class_entropy": robust_entropy, "robust_mixed_mean_class_entropy": robust_mixed["mean_class_entropy"]}  # fmt: skip
    for metric in ("worst", "mean"):
        argmin, best = {}, {}
        for space in SPACES:
            table = per_alpha[space]
            argmin[space] = min(table, key=lambda a: table[a][metric])
            best[space] = table[argmin[space]][metric]
        at_zero = per_alpha["class"]["0"][metric]
        out[metric] = {
            "argmin_alpha": argmin,
            "best": best,
            "class_at_alpha_0": at_zero,
            "predicted_tuned_gap": best["class"] - best["drug"],
            "P2": at_zero - best["class"] > m,
            "P3": best["drug"] - best["class"] > m,
        }
    v_det, v_rand = -robust_deterministic["worst"], -min(robust_mixed["worst"], robust_deterministic["worst"])
    out["V_rand_minus_V_det"] = v_rand - v_det
    out["randomisation_value_at_least_threshold"] = v_rand - v_det >= threshold
    out["all_hold_on_worst"] = bool(out["P1"] and out["worst"]["P2"] and out["worst"]["P3"])
    out["all_hold_on_mean"] = bool(out["P1"] and out["mean"]["P2"] and out["mean"]["P3"])
    return out


def references(nominal: Nominal, kernel: Kernel) -> dict:
    """Uniform over drugs, uniform over mechanisms and the best nominal rotation on the family."""
    Q, A, K = nominal.horizon, nominal.n_drugs, nominal.n_classes
    schedules = {
        "uniform over drugs": torch.full((Q, A), 1.0 / A, dtype=torch.float64),
        "uniform over mechanisms": torch.full((Q, K), 1.0 / K, dtype=torch.float64) @ nominal.assignment("uniform"),
        "best nominal rotation": rotation_start(nominal) @ nominal.assignment("uniform"),
    }
    return {name: {k: v for k, v in describe_schedule(nominal, kernel, s).items() if k != "schedule"} for name, s in schedules.items()}


def predict(class_sizes: tuple[int, ...], cells: dict, steps: int | None = None, horizon: int | None = None) -> dict:
    """Every table for one structure: schedules, the three families, their gates and the references."""
    nominal = build_nominal(class_sizes, cells, horizon)
    optimiser = cells["optimiser"]
    steps = optimiser["steps"] if steps is None else steps
    n_random, seed, lr = optimiser["random_starts"], optimiser["seed"], optimiser["learning_rate"]
    det = optimiser["deterministic_search"]
    merges = [m["name"] for m in cells["families"]["coarsened_map"]["merges"]]

    problems = [{"space": space, "alpha": float(a), "merge": None} for space in SPACES for a in cells["alphas"]]
    problems += [{"space": "class", "alpha": float(a), "merge": merge} for merge in merges for a in cells["alphas"]]
    solved = soft_optimal_schedules(nominal, problems, steps, n_random, seed, lr)
    by_key = lambda space, merge=None: [s for s in solved if s["space"] == space and s["merge"] == merge]  # noqa: E731

    families = {}
    kernels = {"E_mech": mechanism_family(nominal, cells), "E_drug": drug_family(nominal, cells)}
    kernels["coarsened_map"] = Kernel.stack(nominal_kernel(nominal), kernels["E_mech"])
    for family, kernel in kernels.items():
        first = robust_mixed_schedule(nominal, kernel, steps, n_random, seed, lr)
        informed = [torch.tensor(first["schedule"], dtype=torch.float64).argmax(-1), (rotation_start(nominal) @ nominal.assignment("uniform")).argmax(-1)]
        deterministic = best_deterministic_schedule(nominal, kernel, informed, det["random_starts"], seed, det["max_sweeps"])
        # second pass: the deterministic optimum joins the starts, so the mixed search can only improve on it
        robust = robust_mixed_schedule(nominal, kernel, steps, n_random, seed, lr, (torch.tensor(deterministic["schedule"], dtype=torch.float64),))
        robust["first_pass_worst"] = first["worst"]
        entry = {"scenarios": list(kernel.names), "robust_mixed": robust, "robust_deterministic": deterministic, "references": references(nominal, kernel)}
        if family == "coarsened_map":
            drug_table = evaluate_space(nominal, kernel, by_key("drug"), ("uniform",))
            entry["merges"] = {}
            for merge in merges:
                per_alpha = {"class": evaluate_space(nominal, kernel, by_key("class", merge), ("uniform",)), "drug": drug_table}
                entry["merges"][merge] = {"per_alpha": per_alpha, "gates": gates(per_alpha, robust, deterministic, cells)}
        else:
            readings = tuple(cells["families"]["E_drug"]["within_class_readings"]) if family == "E_drug" else ("uniform",)
            per_alpha = {space: evaluate_space(nominal, kernel, by_key(space), readings) for space in SPACES}
            gate_table = per_alpha if readings == ("uniform",) else {space: {a: row["uniform"] for a, row in per_alpha[space].items()} for space in SPACES}
            entry["per_alpha"] = per_alpha
            entry["gates"] = gates(gate_table, robust, deterministic, cells)
        families[family] = entry

    schedules = {}
    for s in solved:
        key = s["space"] if s["merge"] is None else f"class[{s['merge']}]"
        schedules.setdefault(key, {})[f"{s['alpha']:g}"] = {k: v for k, v in s.items() if k not in ("masses", "space", "merge", "alpha")}
    return {
        "class_sizes": list(nominal.class_sizes),
        "nominal": {
            "kappa": nominal.kappa.tolist(), "delta": nominal.delta.tolist(), "r0": nominal.r0.tolist(), "lam": nominal.lam, "delay": nominal.delay,
            "horizon_quarters": nominal.horizon, "gamma": nominal.gamma, "reward_scale": nominal.reward_scale, "steps": steps,
        },  # fmt: skip
        "schedules": schedules,
        "families": families,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--class-sizes", type=int, nargs="+", required=True, metavar="N")
    parser.add_argument("--cells", type=Path, default=DEFAULT_CELLS, help="the scenario cell file; its hash is written into the output")
    parser.add_argument("--out", type=Path, default=Path("runs/predict"))
    args = parser.parse_args()
    if len(args.class_sizes) < 2 or min(args.class_sizes) < 1:
        parser.error("--class-sizes needs at least two classes of at least one drug each")
    if args.out.exists() and not args.out.is_dir():
        parser.error(f"--out {args.out} exists and is not a directory")
    torch.set_num_threads(1)
    try:
        cells, cells_sha = load_cells(args.cells)
        sizes = tuple(args.class_sizes)
        role = structure_role(cells, sizes)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    git = git_state()
    started = time.time()
    result = predict(sizes, cells)
    relative = lambda p: Path(os.path.relpath(Path(p).resolve(), ROOT)).as_posix()  # noqa: E731
    report = {
        "script": "experiments/predict_robust_gap.py",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cells_path": relative(args.cells),
        "cells_sha256": cells_sha,
        "cells": cells,
        "git": git,
        "role": role,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds": round(time.time() - started, 1),
        "notes": [
            "Open-loop mean-field prediction: the no-information end of a closed-loop agent.",
            "Mixed schedules per quarter, while the agents sample one drug per quarter.",
            "One alpha for every quarter, while a learned temperature's target is one constraint over states.",
            "robust_mixed and robust_deterministic are local-search values, each a lower bound on its true optimum; V_rand - V_det may overstate the value of randomisation.",
            "E_drug gates use the uniform within-class reading; the adversarial and favourable readings are reported beside it.",
        ],
        **result,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"robust_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"Class sizes {list(sizes)} ({role}); margin m = {cells['margin_m']}")
    for family, entry in result["families"].items():
        blocks = entry["merges"].items() if family == "coarsened_map" else [(None, entry)]
        for merge, block in blocks:
            g = block["gates"]
            label = family if merge is None else f"{family}[{merge}]"
            w = g["worst"]
            print(
                f"  {label}: P1 {g['P1']} ({g['robust_optimum']}, entropy {g['robust_optimum_mean_class_entropy']:.4f})  worst: P2 {w['P2']} P3 {w['P3']}"
                f"  gap {w['predicted_tuned_gap']:+.5f} argmin class {w['argmin_alpha']['class']} drug {w['argmin_alpha']['drug']}"
                f"  mean: P2 {g['mean']['P2']} P3 {g['mean']['P3']} gap {g['mean']['predicted_tuned_gap']:+.5f}"
                f"  V_rand - V_det {g['V_rand_minus_V_det']:+.5f}"
            )
    print(f"\nReport: {relative(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
