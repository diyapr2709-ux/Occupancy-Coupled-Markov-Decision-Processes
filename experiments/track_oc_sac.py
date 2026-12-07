"""Collect every OC-SAC comparison report into one table of outcomes and reinforcement-learning signals.

    .venv/bin/python experiments/track_oc_sac.py            # scans runs/train, runs/oc_sac_vs_sac
    .venv/bin/python experiments/track_oc_sac.py REPORT ...  # only the reports named

Two report kinds are read, both unchanged:
- training reports of experiments/train_agent.py (both variants oc-sac and sac in "runs");
- comparator reports of experiments/train_comparators.py (a "variants" block and a reference variant).

For each report and noise level the table gives, per agent: expected failure rate with its 95% half-width, runs
learned and diverged, share of the every-quarter replanner's gain, class entropy (action entropy minus within-class
entropy) and within-class entropy of the evaluation policy, the temperature at evaluation, the critic's and actor's
choice regret, the critic's value bias, and the learning curve's mean over runs at a quarter, half and the end of
training; then the paired OC-SAC minus comparator difference with its 95% t half-width, the two-level bootstrap interval
where the report has one (training reports), and the reading "lower", "higher" or "no evidence" by whether the
t-interval excludes 0.

Rows that cannot carry a verdict or need one qualified:
- a comparator other than SAC has had no parity tuning (DQN and PPO variants run at published configurations, the other
  SAC-family variants at OC-SAC's settings; only OC-SAC and SAC have val selections, runs/val_selection/), so its row
  reads "untuned, not a parity comparison" and gives no verdict;
- "comparison with a non-learning agent" when either agent learned on fewer than half its runs, and "runs learned not
  recorded" when the report has no count;
- "borderline" when the t-interval and the two-level bootstrap disagree on excluding 0 (the t-interval treats the ten
  evaluation episodes as fixed; the bootstrap also resamples them and over-counts the seed-by-episode residual, so it is
  conservative; experiments/crossed_design.py gives the unbiased crossed interval);
- "episode-conditional" when the t-interval and the moments crossed seeds-and-episodes 95% interval (computed from the
  runs' per-episode rates, shown in its own column) disagree on excluding 0;
- "d = 0 on every seed" when the two agents' runs are identical (temperature 0);
- "occupancy form: unruled PRE-EMPTS hit (DAC), descriptive only" when any agent ran with entropy_of=occupancy
  (decisions/2026-12-06.md, the stop on that line);
- "non-one-hot C: pushforward normalisation defect" when a row of the trained cross-resistance matrix loads on more
  than one mechanism,
  since the pushforward and hybrid spaces then reward a single broad-spectrum drug as if it were diversity
  (decisions/2026-12-06.md, R-26 check);
- "a heuristic beats the replanner" when a heuristic of the report (not a planner variant) fails less than the
  every-quarter replanner,
  so "learned" (more than half the replanner's gain over uniform) is a weak bar there.
Every value is read from the report; the only arithmetic is the class entropy (a difference of two logged entropies),
the learning-curve means over runs, the crossed interval from the runs' per-episode rates, and the comparisons behind
the flags.

Output: a new Markdown table and a JSON file under runs/oc_sac_tracker/, named by the time of the scan and headed by
the SHA-256 of every report read. Nothing under runs/ is rewritten.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_design import components  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCAN = ("runs/train/train_*.json", "runs/oc_sac_vs_sac/train_*.json", "runs/oc_sac_vs_sac/comparators_*.json",
        "runs/train/comparators_*.json", "runs/oc_sac_improvement/comparators_*.json")  # fmt: skip
PARITY_TUNED = ("sac",)  # the only comparator with a val selection over the CLAUDE.md candidate set
UNTUNED = "untuned, not a parity comparison"
REPLANNER = "oracle[replans every quarter]"


def reading(mean: float | None, half: float | None) -> str:
    if mean is None or half is None:
        return "not measured"
    if mean + half < 0:
        return "lower"
    if mean - half > 0:
        return "higher"
    return "no evidence"


def excludes_zero(interval) -> bool | None:
    return None if not isinstance(interval, list) else interval[0] > 0 or interval[1] < 0


def flags(row: dict, baselines: dict | None = None, paired_sd: float | None = None) -> list[str]:
    """The qualifications a row's reading needs; see the module docstring."""
    out = []
    counts = [(a.get("learned"), a.get("runs")) for a in (row["oc-sac"], row["comparator_row"])]
    if any(learned is None or runs is None for learned, runs in counts):
        out.append("runs learned not recorded")
    elif any(2 * learned < runs for learned, runs in counts):
        out.append("comparison with a non-learning agent")
    t_interval = row.get("d_interval")
    if t_interval is None and row.get("d_mean") is not None and row.get("d_ci95") is not None:
        t_interval = [row["d_mean"] - row["d_ci95"], row["d_mean"] + row["d_ci95"]]
    boot = excludes_zero(row.get("d_two_level_bootstrap"))
    if boot is not None and excludes_zero(t_interval) is not None and boot != excludes_zero(t_interval):
        out.append("borderline: t-interval and two-level bootstrap disagree")
    crossed = excludes_zero(row.get("d_crossed95"))
    if crossed is not None and excludes_zero(t_interval) is not None and crossed != excludes_zero(t_interval):
        out.append("episode-conditional: t-interval and crossed interval disagree")
    if row.get("d_mean") == 0 and paired_sd == 0:
        out.append("d = 0 on every seed")
    means = {name: b.get("mean") for name, b in (baselines or {}).items() if isinstance(b, dict) and b.get("mean") is not None}
    if REPLANNER in means:
        # planner variants ("oracle...") tie the replanner without noise by construction; only heuristics are compared
        better = sorted((m, name) for name, m in means.items() if not name.startswith("oracle") and m < means[REPLANNER])
        if better:
            out.append(f"a heuristic beats the replanner ({better[0][1]} {better[0][0]:.4f} against {means[REPLANNER]:.4f})")
    return out


def crossed95(runs: list[dict], first: str, second: str, sigma: float) -> list[float] | None:
    """Moments crossed seeds-and-episodes 95% interval of first minus second, from the runs' per-episode rates."""
    per = {v: {r["seed"]: r["expected_failure_rate"] for r in runs if r.get("variant") == v and float(r.get("sigma", 0.0)) == sigma
               and "diverged" not in r and isinstance(r.get("expected_failure_rate"), list)} for v in (first, second)}  # fmt: skip
    seeds = sorted(set(per[first]) & set(per[second]))
    lengths = {len(per[v][s]) for v in per for s in seeds}
    if len(seeds) < 2 or len(lengths) != 1 or lengths.pop() < 2:
        return None
    return components([[a - b for a, b in zip(per[first][s], per[second][s])] for s in seeds])["interval"]


def report_flags(report: dict, settings: dict) -> list[str]:
    """Qualifications that follow from how the report was trained, whatever its outcome."""
    out = []
    if any("entropy_of=occupancy" in value for values in settings.values() for value in values):
        out.append("occupancy form: unruled PRE-EMPTS hit (DAC), descriptive only")
    rows = (report.get("instance") or {}).get("cross_resistance") or []
    if any(sum(1 for v in row if v != 0) > 1 for row in rows):  # the defect needs a row loading on two mechanisms
        out.append("non-one-hot C: pushforward normalisation defect")
    return out


def platform(report: dict) -> str | None:
    """The report's platform name, or the first characters of its platform fingerprint when it records no name."""
    fingerprint = report.get("platform_fingerprint")
    return report.get("platform") or (f"fp {fingerprint[:8]}" if isinstance(fingerprint, str) else None)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def curve_points(runs: list[dict], variant: str, sigma: float) -> dict:
    """Mean over the variant's runs of its learning curve at a quarter, half and the end of training."""
    curves = [r["learning_curve"] for r in runs if r.get("variant") == variant and float(r.get("sigma", 0.0)) == sigma
              and r.get("learning_curve")]  # fmt: skip
    if not curves:
        return {}
    length = min(len(c) for c in curves)
    points = {"quarter": max(0, length // 4 - 1), "half": max(0, length // 2 - 1), "end": length - 1}
    return {name: _mean([c[i] for c in curves]) for name, i in points.items()}


def agent_row(summary: dict, runs: list[dict], variant: str, sigma: float) -> dict:
    """The outcome and the training signals of one agent at one noise level, read from a training report."""
    s = summary.get(variant, {})
    rate = s.get("expected_failure_rate", {})
    entropy = s.get("policy_entropy", {}) or {}
    critic = s.get("critic", {}) or {}
    alpha = s.get("alpha_at_evaluation", {}) or {}
    share = s.get("share_of_replanner_gain", {}) or {}
    action, within = entropy.get("action"), entropy.get("within_class")
    return {
        "failure_mean": rate.get("mean"), "failure_ci95": rate.get("ci95"),
        "learned": s.get("runs_learned"), "runs": s.get("runs"), "diverged": s.get("diverged"),
        "share_of_replanner_gain": share.get("mean"),
        "class_entropy": None if action is None or within is None else action - within, "within_class_entropy": within,
        "alpha_at_evaluation": alpha.get("mean"),
        "critic_choice_regret": critic.get("critic_choice_regret"), "actor_choice_regret": critic.get("actor_choice_regret"),
        "critic_value_bias": critic.get("value_bias"),
        "learning_curve": curve_points(runs, variant, sigma),
    }  # fmt: skip


def training_rows(path: Path, report: dict) -> list[dict]:
    variants = {r.get("variant") for r in report.get("runs", [])}
    if not {"oc-sac", "sac"} <= variants:
        return []
    args = report.get("args", {})
    rows = []
    for sigma_key, summary in report.get("summary", {}).items():
        sigma = float(sigma_key)
        paired = summary.get("oc-sac minus sac (paired by seed)", {}) or {}
        comparison = summary.get("paired comparison", {}) or {}
        row = {
            "report": path.name, "kind": "training", "tier": args.get("tier"), "platform": platform(report),
            "class_sizes": args.get("class_sizes"), "quarters": args.get("quarters"), "seeds": len(args.get("seeds") or []),
            "settings": {"both": args.get("set", []), "oc-sac": args.get("set_oc_sac", []), "sac": args.get("set_sac", [])},
            "noise": sigma, "comparator": "sac",
            "oc-sac": agent_row(summary, report["runs"], "oc-sac", sigma),
            "comparator_row": agent_row(summary, report["runs"], "sac", sigma),
            "d_mean": paired.get("mean"), "d_ci95": paired.get("ci95"),
            "d_two_level_bootstrap": comparison.get("two_level_bootstrap_ci95_of_mean_difference"),
            "d_crossed95": crossed95(report["runs"], "oc-sac", "sac", sigma),
            "probability_oc_sac_fails_less": comparison.get("probability_oc_sac_fails_less"),
            "reading": reading(paired.get("mean"), paired.get("ci95")),
        }  # fmt: skip
        row["flags"] = report_flags(report, row["settings"]) + flags(row, summary.get("baselines"), paired.get("std"))
        rows.append(row)
    return rows


def comparator_rows(path: Path, report: dict) -> list[dict]:
    args = report.get("args", {})
    reference = args.get("reference", "oc-sac")
    rows = []
    for sigma_key, summary in report.get("summary", {}).items():
        ref = summary.get(reference, {})
        for name, block in summary.items():
            if not name.endswith(f"minus {reference} (paired by seed)"):
                continue
            other = name.split(" minus ")[0]
            interval = block.get("ci95")
            half = None if not isinstance(interval, list) else (interval[1] - interval[0]) / 2
            mean = block.get("mean")
            row = {
                "report": path.name, "kind": "comparators", "tier": args.get("tier"), "platform": platform(report),
                "class_sizes": args.get("class_sizes"), "quarters": args.get("quarters"), "seeds": len(args.get("seeds") or []),
                "settings": {"both": args.get("set", []), "reference": args.get("set_reference", []),
                             "comparator": args.get("set_comparator", [])},
                "noise": float(sigma_key), "comparator": other,
                "oc-sac": {"failure_mean": ref.get("mean"), "learned": ref.get("runs_learned"), "runs": ref.get("runs"),
                           "diverged": ref.get("diverged"), "alpha_at_evaluation": ref.get("alpha_at_evaluation")},
                "comparator_row": {"failure_mean": summary.get(other, {}).get("mean"),
                                   "learned": summary.get(other, {}).get("runs_learned"),
                                   "runs": summary.get(other, {}).get("runs"), "diverged": summary.get(other, {}).get("diverged")},
                # the comparator report gives "comparator minus reference"; the tracker states OC-SAC minus comparator
                "d_mean": None if mean is None else -mean, "d_ci95": half,
                "d_interval": None if not isinstance(interval, list) else [-interval[1], -interval[0]],
                "d_two_level_bootstrap": None,  # comparator reports carry no two-level bootstrap
                "d_crossed95": crossed95(report.get("runs", []), reference, other, float(sigma_key)),
                "reading": UNTUNED if other not in PARITY_TUNED
                           else "not measured" if mean is None or not isinstance(interval, list)
                           else ("lower" if -interval[0] < 0 else "higher" if -interval[1] > 0 else "no evidence"),
            }  # fmt: skip
            row["flags"] = report_flags(report, row["settings"]) + flags(row, summary.get("baselines"))
            rows.append(row)
    return rows


def fmt(value, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def markdown(rows: list[dict], digests: dict[str, str]) -> str:
    verdicts = [r for r in rows if r["reading"] in ("lower", "higher", "no evidence")]
    separated = sum(r["reading"] in ("lower", "higher") for r in verdicts)
    lines = ["# OC-SAC tracker: outcomes and training signals", "",
             f"Scanned {datetime.now():%Y-%m-%d %H:%M}. Every value is read from the report named in its row. "
             "d is OC-SAC minus the comparator in expected failure rate; negative means OC-SAC fails less. "
             "Dev and val rows are diagnostics; only a preregistered test-tier score is a result.", "",
             f"{len(verdicts)} rows carry a verdict, {separated} of them \"lower\" or \"higher\". Each row is read alone at 95% with "
             "no multiplicity correction, and many rows share seeds and reports, so a separated row is a lead for a "
             "preregistered test, not evidence by itself. Comparator rows other than SAC are untuned and carry no verdict. "
             "The t-interval holds the ten evaluation episodes fixed; \"borderline\" marks rows where the two-level "
             "bootstrap disagrees with it, \"episode-conditional\" rows where the moments crossed interval over seeds and "
             "episodes (experiments/crossed_design.py) does; the crossed interval keeps nominal coverage, the bootstrap "
             "does not (runs/results_critique/coverage_20261207_012219.txt).", "",
             "| report | tier | platform | classes | decisions | seeds | settings | noise | vs | OC-SAC fail | vs fail | d (95% t) | "
             "two-level bootstrap | crossed 95% | reading | flags | learned oc/vs | H_class oc/vs | alpha oc/vs | regret oc/vs | curve oc q/h/end |",
             "|" + "---|" * 21]  # fmt: skip
    for r in rows:
        oc, other = r["oc-sac"], r["comparator_row"]
        settings = "; ".join(f"{k} {' '.join(v)}" for k, v in r["settings"].items() if v)
        curve = oc.get("learning_curve") or {}
        lines.append("| " + " | ".join([
            r["report"], fmt(r["tier"]), fmt(r["platform"]), fmt(r["class_sizes"]), fmt(r["quarters"]), fmt(r["seeds"]), settings,
            fmt(r["noise"], 1), r["comparator"], fmt(oc.get("failure_mean")), fmt(other.get("failure_mean")),
            f"{fmt(r['d_mean'], 5)} +/- {fmt(r['d_ci95'], 5)}",
            "-" if r.get("d_two_level_bootstrap") is None else "[{:+.5f}, {:+.5f}]".format(*r["d_two_level_bootstrap"]),
            "-" if r.get("d_crossed95") is None else "[{:+.5f}, {:+.5f}]".format(*r["d_crossed95"]),
            r["reading"], "; ".join(r.get("flags", [])) or "-",
            f"{fmt(oc.get('learned'))}/{fmt(other.get('learned'))} of {fmt(oc.get('runs'))}",
            f"{fmt(oc.get('class_entropy'), 3)}/{fmt(other.get('class_entropy'), 3)}",
            f"{fmt(oc.get('alpha_at_evaluation'), 3)}/{fmt(other.get('alpha_at_evaluation'), 3)}",
            f"{fmt(oc.get('critic_choice_regret'), 4)}/{fmt(other.get('critic_choice_regret'), 4)}",
            "/".join(fmt(curve.get(k), 3) for k in ("quarter", "half", "end")),
        ]) + " |")  # fmt: skip
    lines += ["", "## Reports read (SHA-256)", ""] + [f"- {name} {digest}" for name, digest in sorted(digests.items())]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    paths = [Path(p) for p in argv] if argv else sorted({p for pattern in SCAN for p in ROOT.glob(pattern)})
    rows, digests = [], {}
    for path in paths:
        raw = path.read_bytes()
        report = json.loads(raw)
        found = comparator_rows(path, report) if "variants" in report else training_rows(path, report)
        if found:
            digests[path.name] = hashlib.sha256(raw).hexdigest()
            rows += found
    out = ROOT / "runs" / "oc_sac_tracker"
    out.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    with open(out / f"tracker_{stamp}.md", "x", encoding="utf-8") as handle:
        handle.write(markdown(rows, digests))
    with open(out / f"tracker_{stamp}.json", "x", encoding="utf-8") as handle:
        json.dump({"rows": rows, "reports": digests}, handle, indent=1)
    print(f"{len(rows)} rows from {len(digests)} reports -> runs/oc_sac_tracker/tracker_{stamp}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
