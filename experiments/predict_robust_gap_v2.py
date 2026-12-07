"""Robust pre-training predictor, second dated version: a headroom pre-gate and a stronger robust search.

    python experiments/predict_robust_gap_v2.py --class-sizes 8 5 4 2 1
    python experiments/predict_robust_gap_v2.py --class-sizes 5 4 3 3 3 2 2 1 1 --threads 4

Same model, families, soft-optimal solves and tables as predict_robust_gap.py, which is imported
unchanged, with the changes the 2026-12-06 adversarial review asked for (decisions/2026-12-06.md):

    headroom      class entropy's worst-scenario failure at alpha 0 minus the robust mixed
                  schedule's worst-scenario failure, compared with the cell file's threshold
                  (2m) and written before the P gates, so a failed gate is classified in the
                  output as "no headroom" (no open-loop hedge of any kind can gain m) or "no
                  entropy value" (a hedge could, but entropy does not buy it);
    search        the robust mixed schedule is found with a log-sum-exp smoothing of the
                  worst case over scenarios, annealed to the exact max, from 64 starts that
                  include every robust mixed schedule the 2026-12-05 output files hold for the
                  structure, uniform over mechanisms and the deterministic optimum, over 2000
                  Adam steps; the best iterate is kept by its exact worst-scenario failure;
    alphas        0.15, 0.2 and 0.25 are scanned beside the protocol grid, for the mean field
                  only; gates are evaluated on the protocol grid and repeated on the union.

The three known gaps of the first version stand: open loop; mixed per quarter while the agents
sample one drug per quarter; one alpha for every quarter. Both robust searches remain local
optimisers, so V_rand - V_det may overstate the value of randomisation.
"""

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

import predict_robust_gap as v1
from train_agent import ROOT, git_state

DEFAULT_CELLS = Path("experiments") / "cells" / "2026-12-06-robust-scenarios-v2.json"
SEED_FILES = "runs/predict/robust_20261205_*.json"  # the first version's outputs, superseded and citable alike


def load_cells(path: Path) -> tuple[dict, str]:
    """The v2 cell file's content and SHA-256, with the first version's checks and the v2 blocks present."""
    raw = path.read_bytes()
    cells = json.loads(raw.decode("utf-8"))
    if cells.get("schema") != 2:
        raise ValueError(f"{path} has schema {cells.get('schema')!r}, this script reads 2")
    _check_v1_blocks(cells, path)
    extra = cells["mean_field_only_alphas"]
    if any(a <= 0 for a in extra) or set(extra) & set(cells["alphas"]):
        raise ValueError(f"{path}: mean-field-only alphas must be positive and outside the protocol grid")
    search = cells["optimiser"]["robust_search"]
    if search["starts"] < 1 or search["steps"] < 1 or not 0 < search["tau_end"] <= search["tau_start"] or not 0 <= search["anneal_fraction"] <= 1:
        raise ValueError(f"{path}: robust_search needs starts, steps >= 1, 0 < tau_end <= tau_start and anneal_fraction in [0, 1]")
    if cells["gates"]["headroom_threshold"] <= 0:
        raise ValueError(f"{path}: headroom_threshold must be positive")
    return cells, hashlib.sha256(raw).hexdigest()


def _check_v1_blocks(cells: dict, path: Path) -> None:
    """The first version's validity checks, applied to the blocks the two cell files share."""
    if cells["margin_m"] <= 0 or min(cells["alphas"]) < 0 or len(set(cells["alphas"])) != len(cells["alphas"]):
        raise ValueError(f"{path}: need margin_m > 0 and distinct alphas >= 0")
    if tuple(cells["entropy_spaces"]) != v1.SPACES:
        raise ValueError(f"{path}: entropy spaces must be {v1.SPACES}")
    for pulse in cells["families"]["E_mech"]["importation_pulses"]:
        if not 0 <= pulse["quarter_index"] < cells["nominal"]["horizon_quarters"] or not 0 < pulse["delta_r"] <= 1:
            raise ValueError(f"{path}: pulse {pulse} is outside the horizon or not a carriage increment in (0, 1]")
    if any(not 0 < s < 1 for s in cells["families"]["E_drug"]["spreads"]) or any(f <= 0 for f in cells["families"]["E_mech"]["kappa_factors"]):
        raise ValueError(f"{path}: spreads must lie in (0, 1) and kappa factors be positive")


def seed_schedules(class_sizes: tuple[int, ...], paths: list[Path]) -> tuple[dict[str, list[torch.Tensor]], list[dict]]:
    """Every family's robust mixed schedule from earlier output files of the same structure, and where each came from."""
    by_family, sources = {}, []
    for path in sorted(paths):
        raw = path.read_bytes()
        report = json.loads(raw.decode("utf-8"))
        if tuple(report.get("class_sizes", ())) != tuple(class_sizes):
            continue
        for family, entry in report["families"].items():
            schedule = torch.tensor(entry["robust_mixed"]["schedule"], dtype=torch.float64)
            by_family.setdefault(family, []).append(schedule)
        sources.append({"path": Path(os.path.relpath(path.resolve(), ROOT)).as_posix(), "sha256": hashlib.sha256(raw).hexdigest(), "families": sorted(report["families"])})
    return by_family, sources


def smoothed_worst(per_scenario: torch.Tensor, tau: float | None) -> torch.Tensor:
    """Log-sum-exp over the scenario axis at temperature tau, an upper bound on the max that tends to it; the exact max at tau None."""
    if tau is None:
        return per_scenario.amax(0)
    return tau * torch.logsumexp(per_scenario / tau, 0)


def tau_schedule(spec: dict) -> list[float | None]:
    """Per-step temperatures: geometric from tau_start to tau_end over the annealed fraction, then exact."""
    steps, annealed = spec["steps"], int(round(spec["anneal_fraction"] * spec["steps"]))
    ratio = (spec["tau_end"] / spec["tau_start"]) ** (1.0 / max(annealed - 1, 1))
    return [spec["tau_start"] * ratio**k for k in range(annealed)] + [None] * (steps - annealed)


def robust_mixed_schedule(nominal: v1.Nominal, kernel: v1.Kernel, spec: dict, informed: list[torch.Tensor]) -> dict:
    """Drug-level open-loop schedule with the lowest exact worst-scenario failure found by the annealed search.

    Starts: uniform over drugs, the best nominal rotation, uniform over mechanisms, each
    informed drug schedule, and standard normal logits to make up the cell file's count.
    """
    uniform = nominal.assignment("uniform")
    fixed = [
        torch.full((nominal.horizon, nominal.n_drugs), 1.0 / nominal.n_drugs, dtype=torch.float64),
        v1.rotation_start(nominal) @ uniform,
        torch.full((nominal.horizon, nominal.n_classes), 1.0 / nominal.n_classes, dtype=torch.float64) @ uniform,
        *informed,
    ]
    n_random = max(spec["starts"] - len(fixed), 0)
    generator = torch.Generator().manual_seed(spec["seed"])
    logits = torch.cat([
        torch.stack([s.clamp_min(1e-6).log() for s in fixed]),
        torch.randn(n_random, nominal.horizon, nominal.n_drugs, generator=generator, dtype=torch.float64),
    ]).requires_grad_(True)  # fmt: skip
    opt = torch.optim.Adam([logits], lr=spec["learning_rate"])
    taus = tau_schedule(spec)
    best = (float("inf"), logits.detach()[0].clone(), 0)
    for step in range(spec["steps"] + 1):
        per_scenario = v1.simulate(nominal, kernel, torch.softmax(logits, -1)).mean(-1)  # (S, R)
        exact = torch.nan_to_num(per_scenario.detach().amax(0), nan=float("inf"))
        i = int(exact.argmin())
        if exact[i].item() < best[0]:
            best = (exact[i].item(), logits.detach()[i].clone(), step)
        if step < spec["steps"]:
            opt.zero_grad()
            smoothed_worst(per_scenario, taus[step]).sum().backward()
            opt.step()
    out = v1.describe_schedule(nominal, kernel, torch.softmax(best[1], -1))
    out.update({"starts": int(logits.shape[0]), "informed_starts": len(fixed), "steps": spec["steps"], "best_found_at_step": best[2]})
    return out


def gates(per_alpha: dict, robust_mixed: dict, robust_deterministic: dict, cells: dict) -> dict:
    """The headroom pre-gate first, then the first version's P gates on the protocol grid and on the union grid.

    classification: "no headroom" when class entropy at alpha 0 is within the threshold of the
    robust mixed schedule on the worst-scenario metric, so no open-loop hedge could gain m;
    otherwise "gate passes" or "no entropy value" by P1, P2 and P3 on the worst metric.
    """
    threshold = cells["gates"]["headroom_threshold"]
    headroom = per_alpha["class"]["0"]["worst"] - robust_mixed["worst"]
    protocol = {f"{a:g}" for a in cells["alphas"]}
    restricted = {space: {a: row for a, row in table.items() if a in protocol} for space, table in per_alpha.items()}
    on_protocol = v1.gates(restricted, robust_mixed, robust_deterministic, cells)
    classification = "no headroom" if headroom < threshold else ("gate passes" if on_protocol["all_hold_on_worst"] else "no entropy value")
    return {
        "headroom": headroom,
        "headroom_threshold": threshold,
        "headroom_passes": headroom >= threshold,
        "classification": classification,
        "classification_on_mean": "no headroom" if headroom < threshold else ("gate passes" if on_protocol["all_hold_on_mean"] else "no entropy value"),
        **on_protocol,
        "extended_grid": v1.gates(per_alpha, robust_mixed, robust_deterministic, cells),
    }


def predict(class_sizes: tuple[int, ...], cells: dict, seeds: dict[str, list[torch.Tensor]], steps: int | None = None,
            robust_steps: int | None = None, horizon: int | None = None) -> dict:  # fmt: skip
    """Every table for one structure, as the first version lays them out, with the v2 search and gates."""
    nominal = v1.build_nominal(class_sizes, cells, horizon)
    optimiser = cells["optimiser"]
    steps = optimiser["steps"] if steps is None else steps
    search = dict(optimiser["robust_search"])
    if robust_steps is not None:
        search["steps"] = robust_steps
    det = optimiser["deterministic_search"]
    alphas = sorted(set(cells["alphas"]) | set(cells["mean_field_only_alphas"]))
    merges = [m["name"] for m in cells["families"]["coarsened_map"]["merges"]]

    problems = [{"space": space, "alpha": float(a), "merge": None} for space in v1.SPACES for a in alphas]
    problems += [{"space": "class", "alpha": float(a), "merge": merge} for merge in merges for a in alphas]
    solved = v1.soft_optimal_schedules(nominal, problems, steps, optimiser["random_starts"], optimiser["seed"], optimiser["learning_rate"])
    by_key = lambda space, merge=None: [s for s in solved if s["space"] == space and s["merge"] == merge]  # noqa: E731
    uniform = nominal.assignment("uniform")

    families = {}
    kernels = {"E_mech": v1.mechanism_family(nominal, cells), "E_drug": v1.drug_family(nominal, cells)}
    kernels["coarsened_map"] = v1.Kernel.stack(v1.nominal_kernel(nominal), kernels["E_mech"])
    for family, kernel in kernels.items():
        seeded = seeds.get(family, [])
        informed = [(v1.rotation_start(nominal) @ uniform).argmax(-1), *[s.argmax(-1) for s in seeded]]
        deterministic = v1.best_deterministic_schedule(nominal, kernel, informed, det["random_starts"], optimiser["seed"], det["max_sweeps"])
        robust = robust_mixed_schedule(nominal, kernel, search, [torch.tensor(deterministic["schedule"], dtype=torch.float64), *seeded])
        robust["seeded_schedules"] = len(seeded)
        entry = {"scenarios": list(kernel.names), "robust_mixed": robust, "robust_deterministic": deterministic, "references": v1.references(nominal, kernel)}
        if family == "coarsened_map":
            drug_table = v1.evaluate_space(nominal, kernel, by_key("drug"), ("uniform",))
            entry["merges"] = {}
            for merge in merges:
                per_alpha = {"class": v1.evaluate_space(nominal, kernel, by_key("class", merge), ("uniform",)), "drug": drug_table}
                entry["merges"][merge] = {"per_alpha": per_alpha, "gates": gates(per_alpha, robust, deterministic, cells)}
        else:
            readings = tuple(cells["families"]["E_drug"]["within_class_readings"]) if family == "E_drug" else ("uniform",)
            per_alpha = {space: v1.evaluate_space(nominal, kernel, by_key(space), readings) for space in v1.SPACES}
            gate_table = per_alpha if readings == ("uniform",) else {space: {a: row["uniform"] for a, row in per_alpha[space].items()} for space in v1.SPACES}
            entry["per_alpha"] = per_alpha
            entry["gates"] = gates(gate_table, robust, deterministic, cells)
        families[family] = entry

    schedules = {}
    for s in solved:
        key = s["space"] if s["merge"] is None else f"class[{s['merge']}]"
        schedules.setdefault(key, {})[f"{s['alpha']:g}"] = {k: v for k, v in s.items() if k not in ("masses", "space", "merge", "alpha")}
    return {
        "class_sizes": list(nominal.class_sizes),
        "alphas_scanned": alphas,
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
    parser.add_argument("--cells", type=Path, default=DEFAULT_CELLS, help="the v2 scenario cell file; its hash is written into the output")
    parser.add_argument("--seed-from", type=Path, nargs="*", default=None, help=f"earlier output files whose robust mixed schedules seed the search (default: {SEED_FILES})")
    parser.add_argument("--threads", type=int, default=4, help="torch intra-op threads")
    parser.add_argument("--out", type=Path, default=Path("runs/predict"))
    args = parser.parse_args()
    if len(args.class_sizes) < 2 or min(args.class_sizes) < 1:
        parser.error("--class-sizes needs at least two classes of at least one drug each")
    if args.out.exists() and not args.out.is_dir():
        parser.error(f"--out {args.out} exists and is not a directory")
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    torch.set_num_threads(args.threads)
    try:
        cells, cells_sha = load_cells(args.cells)
        sizes = tuple(args.class_sizes)
        role = v1.structure_role(cells, sizes)
        seed_paths = [Path(p) for p in glob.glob(SEED_FILES)] if args.seed_from is None else list(args.seed_from)
        seeds, sources = seed_schedules(sizes, seed_paths)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    git = git_state()
    started = time.time()
    result = predict(sizes, cells, seeds)
    relative = lambda p: Path(os.path.relpath(Path(p).resolve(), ROOT)).as_posix()  # noqa: E731
    report = {
        "script": "experiments/predict_robust_gap_v2.py",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "imports": {"experiments/predict_robust_gap.py": hashlib.sha256(Path(v1.__file__).read_bytes()).hexdigest()},
        "cells_path": relative(args.cells),
        "cells_sha256": cells_sha,
        "cells": cells,
        "seeded_from": sources,
        "git": git,
        "role": role,
        "threads": args.threads,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds": round(time.time() - started, 1),
        "notes": [
            "Open-loop mean-field prediction: the no-information end of a closed-loop agent.",
            "Mixed schedules per quarter, while the agents sample one drug per quarter.",
            "One alpha for every quarter, while a learned temperature's target is one constraint over states.",
            "robust_mixed and robust_deterministic are local-search values, each a lower bound on its true optimum; V_rand - V_det may overstate the value of randomisation.",
            "headroom = class entropy at alpha 0 minus robust_mixed on the worst-scenario metric; below the threshold the family is classified 'no headroom' and the P gates are not read as a statement about entropy.",
            "Gates are evaluated on the protocol alphas; extended_grid repeats them over the union with the mean-field-only alphas.",
            "E_drug gates use the uniform within-class reading; the adversarial and favourable readings are reported beside it.",
        ],
        **result,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"robust_v2_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"Class sizes {list(sizes)} ({role}); margin m = {cells['margin_m']}; seeded from {len(sources)} earlier file(s)")
    for family, entry in result["families"].items():
        blocks = entry["merges"].items() if family == "coarsened_map" else [(None, entry)]
        for merge, block in blocks:
            g = block["gates"]
            label = family if merge is None else f"{family}[{merge}]"
            w = g["worst"]
            print(f"  {label}: headroom {g['headroom']:+.5f} against {g['headroom_threshold']} -> {g['classification']}")
            print(
                f"    P1 {g['P1']} ({g['robust_optimum']}, entropy {g['robust_optimum_mean_class_entropy']:.4f})  worst: P2 {w['P2']} P3 {w['P3']}"
                f"  gap {w['predicted_tuned_gap']:+.5f} argmin class {w['argmin_alpha']['class']} drug {w['argmin_alpha']['drug']}"
                f"  mean: P2 {g['mean']['P2']} P3 {g['mean']['P3']} gap {g['mean']['predicted_tuned_gap']:+.5f}"
                f"  V_rand - V_det {g['V_rand_minus_V_det']:+.5f}  robust mixed worst {entry['robust_mixed']['worst']:.5f}"
            )
    print(f"\nReport: {relative(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
