"""Audit a comparator report against the training report it is meant to pair with, before any cross-report reading.

    .venv/bin/python experiments/audit_comparator_report.py --comparators runs/train/comparators_<id>.json \\
        --reference runs/train/train_<id>.json

A train_comparators.py report and a train_agent.py report can be read side by side (its comparators against the
training report's SAC or heuristics) only if they share the evaluation episodes and the reference agent. This prints:

1. design identity: tier, condition, class sizes, decisions, evaluation episode count and seeds, training seeds, noise
   levels, platform fingerprint, and the two commits;
2. the shared baselines' per-episode expected failure rates (uniform, the every-quarter replanner), largest absolute
   difference between the reports at each noise level;
3. the reference agent (oc-sac) seed by seed: largest per-episode difference in the sampled and the most-probable-drug
   evaluation, and whether the initial and final weight hashes are equal;
4. per noise level, every other agent and heuristic of both reports against a base agent (--base, by default the
   comparator report's oc-sac) on the same seeds and episodes (other minus base):
   the mean, the 95% t-interval over seeds (episodes fixed), the crossed seeds-and-episodes 95% interval with its variance
   components and the crossed 90% interval that two one-sided tests at a margin read (experiments/crossed_design.py), the per-episode mean difference, and on how many episodes and seeds the
   other fails less. A heuristic has one value per episode, shared by every seed.

Every value is read from the two reports; the only arithmetic is differences, means and intervals. The text and a JSON
file are written under runs/results_critique/ as new files, headed by the SHA-256 of both reports and of this script.
"""

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_design import components  # noqa: E402
from stats import t_interval, t_quantile  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "oc-sac"
DESIGN_KEYS = ("tier", "condition", "class_sizes", "quarters", "episodes", "seeds", "sigmas")


def _runs(report: dict, variant: str, sigma: float) -> dict[int, dict]:
    return {r["seed"]: r for r in report["runs"] if r["variant"] == variant and float(r["sigma"]) == sigma and "diverged" not in r}


def _baselines(report: dict, sigma: float) -> dict[str, list[float]]:
    return {name: stats["expected_failure_rate"] for name, stats in report["baselines"][str(sigma)].items()}


def design(report: dict) -> dict:
    args = report.get("args", {})
    out = {k: args.get(k, report.get(k)) for k in DESIGN_KEYS}
    out["evaluation_episode_seeds"] = report.get("evaluation_episode_seeds")
    out["platform_fingerprint"] = report.get("platform_fingerprint")
    out["commit"] = (report.get("git") or {}).get("commit")
    return out


def reproduction(comparators: dict, reference: dict, sigma: float) -> dict:
    """The reference agent seed by seed in both reports: per-episode differences and weight hashes."""
    a, b = _runs(comparators, REFERENCE, sigma), _runs(reference, REFERENCE, sigma)
    shared = sorted(set(a) & set(b))
    sampled = max((float(np.max(np.abs(np.subtract(a[s]["expected_failure_rate"], b[s]["expected_failure_rate"])))) for s in shared), default=None)
    argmax = max((float(np.max(np.abs(np.subtract(a[s]["argmax"]["expected_failure_rate"], b[s]["argmax"]["expected_failure_rate"])))) for s in shared), default=None)
    hashes = {k: sum(a[s]["parameter_sha256"].get(k) == b[s]["parameter_sha256"].get(k) for s in shared) for k in ("initial", "final")}
    return {"seeds_in_both": len(shared), "seeds_only_in_one": sorted(set(a) ^ set(b)), "max_abs_sampled": sampled,
            "max_abs_argmax": argmax, "initial_hash_equal": hashes["initial"], "final_hash_equal": hashes["final"]}  # fmt: skip


def contrast(other: np.ndarray, base: np.ndarray) -> dict:
    """other minus base on a (seeds, episodes) array; `other` may be one row per episode shared by every seed."""
    d = np.broadcast_to(other, base.shape) - base
    t = t_interval(d.mean(axis=1))
    parts = components(d)
    per_episode = d.mean(axis=0)
    return {
        "mean": float(d.mean()), "t95": [t["mean"] - t["half_width"], t["mean"] + t["half_width"]],
        "crossed95": parts["interval"], "crossed_df": parts["df"],
        # the 90% crossed interval: two one-sided tests at margin m read it, as line B's equivalence rule does
        "crossed90": None if parts["df"] is None else [parts["mean"] - t_quantile(0.95, max(parts["df"], 1.0)) * parts["crossed_se"],
                                                       parts["mean"] + t_quantile(0.95, max(parts["df"], 1.0)) * parts["crossed_se"]],
        "var_seed": parts["var_seed"], "var_episode": parts["var_episode"], "var_residual": parts["var_residual"],
        "per_episode_mean": per_episode.tolist(), "episodes_other_lower": int(np.sum(per_episode < 0)),
        "seeds_other_lower": int(np.sum(d.mean(axis=1) < 0)), "seeds": int(d.shape[0]), "episodes": int(d.shape[1]),
    }  # fmt: skip


def _variants(report: dict) -> list[str]:
    return list(report["variants"]) if "variants" in report else sorted({r["variant"] for r in report["runs"]})


def contrasts(comparators: dict, reference: dict, sigma: float, base: tuple[str, str] = ("comparators", REFERENCE)) -> dict:
    """Every agent of both reports, and every heuristic, minus the base agent (report, variant) on shared seeds."""
    reports = {"comparators": comparators, "reference": reference}
    ref = _runs(reports[base[0]], base[1], sigma)
    out = {}
    for mode in ("sampled", "argmax"):
        def rates(run: dict) -> list[float]:
            return run["expected_failure_rate"] if mode == "sampled" else run["argmax"]["expected_failure_rate"]

        for source, report in reports.items():
            for variant in _variants(report):
                if (source, variant) == base:
                    continue
                runs = _runs(report, variant, sigma)
                seeds = sorted(set(ref) & set(runs))
                if len(seeds) < 2:
                    continue
                rows = np.array([rates(runs[s]) for s in seeds]), np.array([rates(ref[s]) for s in seeds])
                out[f"{variant} ({source} report) [{mode}]"] = contrast(*rows)
        if mode == "sampled":  # heuristics are evaluated once; their rows do not depend on the agent's evaluation mode
            base_rows = np.array([rates(ref[s]) for s in sorted(ref)])
            for source, report in reports.items():
                for name, values in _baselines(report, sigma).items():
                    out[f"{name} ({source} report)"] = contrast(np.asarray(values, dtype=float)[None, :], base_rows)
    return out


def fmt_interval(ci) -> str:
    return "-" if ci is None else f"[{ci[0]:+.5f}, {ci[1]:+.5f}]"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comparators", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--base", default=f"comparators:{REFERENCE}",
                        help="REPORT:VARIANT every contrast subtracts, REPORT one of comparators or reference (default: the comparator report's oc-sac)")
    args = parser.parse_args(argv)
    base = tuple(args.base.split(":", 1))
    if len(base) != 2 or base[0] not in ("comparators", "reference"):
        parser.error(f"--base must be comparators:VARIANT or reference:VARIANT, got {args.base}")
    paths = {"comparators": Path(args.comparators), "reference": Path(args.reference)}
    raw = {k: p.read_bytes() for k, p in paths.items()}
    comparators, reference = (json.loads(raw[k]) for k in ("comparators", "reference"))
    digests = {p.name: hashlib.sha256(raw[k]).hexdigest() for k, p in paths.items()}
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    designs = {"comparators": design(comparators), "reference": design(reference)}
    differing = sorted(k for k in designs["comparators"] if designs["comparators"][k] != designs["reference"][k])
    sigmas = sorted(set(map(float, designs["comparators"]["sigmas"] or [])) & set(map(float, designs["reference"]["sigmas"] or [])))
    result = {"reports": digests, "script_sha256": script, "base": list(base), "design": designs, "design_fields_differing": differing, "noise": {}}
    lines = ["Comparator report audit (experiments/audit_comparator_report.py); dev diagnostic, not a result",
             f"script sha256 {script}"] + [f"{name} sha256 {digest}" for name, digest in digests.items()]  # fmt: skip
    lines.append(f"design fields that differ: {', '.join(differing) if differing else 'none'}"
                 + "".join(f"\n  {k}: comparators {designs['comparators'][k]} | reference {designs['reference'][k]}" for k in differing))  # fmt: skip
    for sigma in sigmas:
        shared = {}
        left, right = _baselines(comparators, sigma), _baselines(reference, sigma)
        for name in sorted(set(left) & set(right)):
            shared[name] = float(np.max(np.abs(np.subtract(left[name], right[name]))))
        rep = reproduction(comparators, reference, sigma)
        rows = contrasts(comparators, reference, sigma, base)
        result["noise"][str(sigma)] = {"shared_baselines_max_abs_difference": shared, "reference_reproduction": rep, "contrasts": rows}
        lines.append(f"\nnoise {sigma}")
        lines.append("  shared baselines, largest per-episode difference between the reports: "
                     + ", ".join(f"{k} {v:.3g}" for k, v in shared.items()))  # fmt: skip
        lines.append(f"  {REFERENCE} in both reports: {rep['seeds_in_both']} seeds; largest per-episode difference sampled "
                     f"{rep['max_abs_sampled']:.3g}, argmax {rep['max_abs_argmax']:.3g}; initial hashes equal on "
                     f"{rep['initial_hash_equal']}, final hashes equal on {rep['final_hash_equal']}; seeds in one report only "
                     f"{rep['seeds_only_in_one'] or 'none'}")  # fmt: skip
        lines.append(f"  other minus {base[1]} of the {base[0]} report (negative: the other fails less); t95 over seeds with the episodes fixed; "
                     "crossed95 over seeds and episodes; s2 seed / episode / residual")
        for name, c in rows.items():
            per_episode = " ".join(f"{v:+.4f}" for v in c["per_episode_mean"])
            df = "-" if c["crossed_df"] is None or math.isnan(c["crossed_df"]) else f"{c['crossed_df']:.1f}"
            lines.append(f"    {name}: {c['mean']:+.5f} t95 {fmt_interval(c['t95'])} crossed95 {fmt_interval(c['crossed95'])} (df {df}), "
                         f"crossed90 {fmt_interval(c['crossed90'])}; "
                         f"s2 {c['var_seed']:.2e} / {c['var_episode']:.2e} / {c['var_residual']:.2e}; lower on "
                         f"{c['episodes_other_lower']}/{c['episodes']} episodes, {c['seeds_other_lower']}/{c['seeds']} seeds; "
                         f"per episode {per_episode}")  # fmt: skip
    out = ROOT / "runs" / "results_critique"
    out.mkdir(parents=True, exist_ok=True)
    # the base is in the name so two audits of one report against different bases in the same second never collide
    stem = f"audit_{Path(args.comparators).stem}_base-{base[0]}-{base[1]}_{datetime.now():%Y%m%d_%H%M%S}"
    text = "\n".join(lines) + "\n"
    with open(out / f"{stem}.txt", "x", encoding="utf-8") as handle:  # never overwrite anything under runs/
        handle.write(text)
    with open(out / f"{stem}.json", "x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    sys.stdout.write(text + f"written runs/results_critique/{stem}.txt\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
