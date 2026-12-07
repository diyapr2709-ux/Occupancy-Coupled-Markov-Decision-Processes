"""Seed counts for a later preregistration, sized from the per-seed paired differences of 40-seed dev reports.

    .venv/bin/python experiments/size_from_dev.py               # every dev report with at least 40 paired seeds
    .venv/bin/python experiments/size_from_dev.py REPORT ...    # only the reports named

For every cell (report, noise level, comparator) it recomputes the per-seed paired difference OC-SAC minus the
comparator from the runs (the mean over the evaluation episodes, diverged runs left out as the report's own summary
leaves them out), checks that its mean and standard deviation equal the report's paired summary, and prints:
- the paired SD over seeds;
- seeds for 80% power of the two-sided 95% paired t-test at the margin m = 0.01 and at the observed mean;
- seeds for 80% probability that the 90% interval lies inside (-m, m) when the true mean is the observed one (line B's
  "equivalent" rule; only where the observed mean lies inside the margin);
- the seed, episode and residual variance components of the seeds-by-episodes array, the crossed standard error and
  95% interval (the mean over seeds and episodes both; experiments/crossed_design.py), and the seeds needed at the report's episode count for 80% power at m when the target is the mean over seeds and
  episodes (none when the episode term alone is too wide);
- runs learned per agent and the flags of experiments/track_oc_sac.py ("comparison with a non-learning agent", "d = 0
  on every seed").
Power is exact (experiments/crossed_design.py). Output: a new text and JSON file under runs/dev_protocol/, headed by the
SHA-256 of every report read and of this script; nothing under runs/ is rewritten.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_design import components, crossed_seeds_for_power, episode_variance_upper, seeds_for_equivalence, seeds_for_power  # noqa: E402
from stats import t_interval  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCAN = ("runs/train/train_*.json", "runs/oc_sac_vs_sac/train_*.json", "runs/train/comparators_*.json",
        "runs/oc_sac_vs_sac/comparators_*.json", "runs/oc_sac_improvement/comparators_*.json")  # fmt: skip
MARGIN = 0.01  # line B's m, the only margin this project has preregistered
MIN_SEEDS = 40
CAVEAT = (
    "Dev SDs only size a later preregistration. CLAUDE.md fixes the seed count in the preregistration before any test "
    "run and never after an outcome is seen; these SDs come from dev seeds on the seen instance and the ten dev "
    "evaluation episodes, and the test tier has its own seeds and episodes. The observed mean is a dev estimate picked "
    "from many cells, so a count sized at it carries that selection (it is printed for scale; m is the design quantity). "
    "Power is that of the two-sided paired t-test at 95%; line B's sign-flip requirement is not modelled, and it cannot "
    "reject below 6 seeds (its smallest two-sided p is 2 / 2^n), while the test-tier guard asks for at least 10 seeds "
    "(experiments/train_agent.py MIN_TEST_SEEDS), so both floors bind before any smaller count printed here. Seed-only "
    "counts hold the evaluation episodes fixed; the crossed count targets the mean over seeds and episodes at the "
    "report's episode count. A cell flagged for a non-learning agent or d = 0 on every seed sizes nothing."
)


class SummaryMismatch(ValueError):
    """The recomputed paired differences disagree with the report's own summary: nothing from the cell is used."""


def _runs(report: dict, variant: str, sigma: float) -> dict[int, list[float]]:
    return {r["seed"]: r["expected_failure_rate"] for r in report["runs"]
            if r["variant"] == variant and float(r["sigma"]) == sigma and "diverged" not in r}  # fmt: skip


def _diverged(report: dict, variant: str, sigma: float) -> int:
    return sum(1 for r in report["runs"] if r["variant"] == variant and float(r["sigma"]) == sigma and "diverged" in r)


def cells(report: dict) -> list[dict]:
    """One cell per noise level and comparator: the (seeds, episodes) array of OC-SAC minus the comparator."""
    out = []
    comparator_report = "variants" in report
    for sigma_key, summary in report.get("summary", {}).items():
        sigma = float(sigma_key)
        others = [v for v in report["variants"] if v != "oc-sac"] if comparator_report else ["sac"]
        for other in others:
            oc, cmp = _runs(report, "oc-sac", sigma), _runs(report, other, sigma)
            seeds = sorted(set(oc) & set(cmp))
            if len(seeds) < 2:
                continue
            d = np.array([np.subtract(oc[s], cmp[s]) for s in seeds], dtype=float)
            per_seed = d.mean(axis=1)
            if comparator_report:
                block = summary.get(f"{other} minus oc-sac (paired by seed)", {})
                expected_mean, expected_sd = (None if block.get("mean") is None else -block["mean"]), None
                learned = {"oc-sac": summary.get("oc-sac", {}), other: summary.get(other, {})}
            else:
                block = summary.get("oc-sac minus sac (paired by seed)", {})
                expected_mean, expected_sd = block.get("mean"), block.get("std")
                learned = {"oc-sac": summary.get("oc-sac", {}), "sac": summary.get("sac", {})}
            sd = float(per_seed.std(ddof=1))
            mismatch = expected_mean is None or abs(per_seed.mean() - expected_mean) > 1e-12
            if expected_sd is not None:
                mismatch = mismatch or abs(sd - expected_sd) > 1e-9
            elif isinstance(block.get("ci95"), list):  # a comparator report gives the interval, not the SD
                mismatch = mismatch or abs(t_interval(per_seed)["half_width"] - (block["ci95"][1] - block["ci95"][0]) / 2) > 1e-9
            if mismatch:
                raise SummaryMismatch(f"{other} at noise {sigma}: recomputed mean {per_seed.mean()!r}, sd {sd!r}; "
                                      f"report mean {expected_mean!r}, block {block!r}")  # fmt: skip
            counts = {k: (v.get("runs_learned"), v.get("runs")) for k, v in learned.items()}
            out.append({"noise": sigma, "comparator": other, "differences": d, "diverged": {k: _diverged(report, k, sigma) for k in learned},
                        "learned": counts})  # fmt: skip
    return out


def size(cell: dict, margin: float = MARGIN) -> dict:
    d = cell["differences"]
    per_seed = d.mean(axis=1)
    mean, sd = float(per_seed.mean()), float(per_seed.std(ddof=1))
    flags = []
    if any(learned is None or runs is None for learned, runs in cell["learned"].values()):
        flags.append("runs learned not recorded")
    elif any(2 * learned < runs for learned, runs in cell["learned"].values()):
        flags.append("comparison with a non-learning agent")
    if sd == 0.0 and mean == 0.0:
        flags.append("d = 0 on every seed")
    parts = components(d)
    sized = not flags
    return {
        "noise": cell["noise"], "comparator": cell["comparator"], "seeds": int(d.shape[0]), "episodes": int(d.shape[1]),
        "diverged": cell["diverged"], "learned": cell["learned"], "flags": flags,
        "mean": mean, "paired_sd": sd,
        "seeds_at_margin": seeds_for_power(margin, sd) if sized else None,
        "seeds_at_observed": seeds_for_power(mean, sd) if sized else None,
        "seeds_equivalence_at_observed": seeds_for_equivalence(mean, sd, margin) if sized else None,
        "var_seed": parts["var_seed"], "var_episode": parts["var_episode"], "var_residual": parts["var_residual"],
        "crossed_se": parts["crossed_se"], "seed_only_se": parts["seed_only_se"], "crossed95": parts["interval"], "crossed_df": parts["df"],
        "crossed_seeds_at_margin": crossed_seeds_for_power(margin, parts, d.shape[1]) if sized else None,
        "var_episode_upper80": episode_variance_upper(parts),
        "crossed_seeds_at_margin_upper80": crossed_seeds_for_power(margin, {**parts, "var_episode": episode_variance_upper(parts)}, d.shape[1])
        if sized else None,
    }  # fmt: skip


def label(report: dict) -> str:
    args = report.get("args", {})
    parts = [" ".join(args.get("set") or [])]
    for key, name in (("set_oc_sac", "oc-sac"), ("set_sac", "sac"), ("set_reference", "oc-sac"), ("set_comparator", "comparators")):
        if args.get(key):
            parts.append(f"{name} {' '.join(args[key])}")
    return " | ".join(p for p in parts if p)


def interval(ci: list[float] | None) -> str:
    return "-" if ci is None else f"[{ci[0]:+.5f}, {ci[1]:+.5f}]"


def count(n: int | None, sized: bool) -> str:
    return "-" if not sized else (">100000" if n is None else str(n))


def main(argv: list[str]) -> int:
    paths = [Path(p) for p in argv] if argv else sorted({p for pattern in SCAN for p in ROOT.glob(pattern)})
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    lines = ["Seed counts from dev paired differences (experiments/size_from_dev.py); dev diagnostic, not a result",
             f"script sha256 {script}", f"margin m = {MARGIN}; target power 0.8", "", CAVEAT, ""]  # fmt: skip
    records, digests = [], {}
    for path in paths:
        raw = path.read_bytes()
        report = json.loads(raw)
        args = report.get("args", {})
        if args.get("tier") != "dev" or ("variants" not in report and not {"oc-sac", "sac"} <= {r.get("variant") for r in report.get("runs", [])}):
            continue
        found = [c for c in cells(report) if c["differences"].shape[0] >= MIN_SEEDS]
        if not found:
            continue
        digests[path.name] = hashlib.sha256(raw).hexdigest()
        platform = report.get("platform") or f"fp {str(report.get('platform_fingerprint'))[:8]}"
        lines.append(f"{path.name}  sha256 {digests[path.name]}  {platform}  classes {args.get('class_sizes')}  "
                     f"decisions {args.get('quarters')}  {label(report)}")  # fmt: skip
        for cell in found:
            s = size(cell)
            sized = not s["flags"]
            learned = ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in s["learned"].items())
            crossed = "-" if s["crossed_se"] is None else f"{s['crossed_se']:.6f}"
            lines.append(
                f"  noise {s['noise']} vs {s['comparator']}: n {s['seeds']} x {s['episodes']} episodes, learned {learned}; "
                f"d {s['mean']:+.5f}, paired SD {s['paired_sd']:.5f}; seeds for 80%: at m {count(s['seeds_at_margin'], sized)}, "
                f"at observed {count(s['seeds_at_observed'], sized)}, equivalence at observed "
                f"{count(s['seeds_equivalence_at_observed'], sized) if abs(s['mean']) < MARGIN else 'outside m'}; "
                f"s2 seed/episode/residual {s['var_seed']:.2e}/{s['var_episode']:.2e}/{s['var_residual']:.2e}, "
                f"SE seed-only {s['seed_only_se']:.6f} crossed {crossed}, crossed95 {interval(s['crossed95'])}; "
                f"crossed seeds at m with {s['episodes']} episodes {count(s['crossed_seeds_at_margin'], sized)}, "
                f"{count(s['crossed_seeds_at_margin_upper80'], sized)} with the episode variance at its upper 80% bound "
                f"{s['var_episode_upper80']:.2e}" + (f"  [{'; '.join(s['flags'])}]" if s["flags"] else ""))  # fmt: skip
            records.append({"report": path.name, "platform": platform, "quarters": args.get("quarters"),
                            "class_sizes": args.get("class_sizes"), "settings": label(report), **s})  # fmt: skip
    usable = [r for r in records if not r["flags"]]
    lines += ["", "Largest paired SD among cells that size anything, by decisions and noise (the conservative input):"]
    for key in sorted({(r["quarters"], r["noise"]) for r in usable}):
        worst = max((r for r in usable if (r["quarters"], r["noise"]) == key), key=lambda r: r["paired_sd"])
        lines.append(f"  {key[0]} decisions, noise {key[1]}: SD {worst['paired_sd']:.5f} ({worst['report']}, vs {worst['comparator']}) "
                     f"-> seeds at m {count(worst['seeds_at_margin'], True)}")  # fmt: skip
    out = ROOT / "runs" / "dev_protocol"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"sizing_{datetime.now():%Y%m%d_%H%M%S}"
    text = "\n".join(lines) + "\n"
    with open(out / f"{stem}.txt", "x", encoding="utf-8") as handle:  # never overwrite anything under runs/
        handle.write(text)
    with open(out / f"{stem}.json", "x", encoding="utf-8") as handle:
        json.dump({"script_sha256": script, "margin": MARGIN, "caveat": CAVEAT, "reports": digests, "cells": records}, handle, indent=1)
    sys.stdout.write(f"{len(records)} cells from {len(digests)} reports -> runs/dev_protocol/{stem}.txt\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
