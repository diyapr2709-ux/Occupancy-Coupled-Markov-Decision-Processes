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
training; then the paired OC-SAC minus comparator difference with its 95% half-width and the reading "lower",
"higher" or "no evidence" by whether that interval excludes 0. Every value is read from the report; the only
arithmetic is the class entropy (a difference of two logged entropies) and the learning-curve means over runs.

Output: a new Markdown table and a JSON file under runs/oc_sac_tracker/, named by the time of the scan and headed by
the SHA-256 of every report read. Nothing under runs/ is rewritten.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN = ("runs/train/train_*.json", "runs/oc_sac_vs_sac/train_*.json", "runs/oc_sac_vs_sac/comparators_*.json",
        "runs/train/comparators_*.json")  # fmt: skip


def reading(mean: float | None, half: float | None) -> str:
    if mean is None or half is None:
        return "not measured"
    if mean + half < 0:
        return "lower"
    if mean - half > 0:
        return "higher"
    return "no evidence"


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
        rows.append({
            "report": path.name, "kind": "training", "tier": args.get("tier"), "platform": report.get("platform"),
            "class_sizes": args.get("class_sizes"), "quarters": args.get("quarters"), "seeds": len(args.get("seeds") or []),
            "settings": {"both": args.get("set", []), "oc-sac": args.get("set_oc_sac", []), "sac": args.get("set_sac", [])},
            "noise": sigma, "comparator": "sac",
            "oc-sac": agent_row(summary, report["runs"], "oc-sac", sigma),
            "comparator_row": agent_row(summary, report["runs"], "sac", sigma),
            "d_mean": paired.get("mean"), "d_ci95": paired.get("ci95"),
            "d_two_level_bootstrap": comparison.get("two_level_bootstrap_ci95_of_mean_difference"),
            "probability_oc_sac_fails_less": comparison.get("probability_oc_sac_fails_less"),
            "reading": reading(paired.get("mean"), paired.get("ci95")),
        })  # fmt: skip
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
            rows.append({
                "report": path.name, "kind": "comparators", "tier": args.get("tier"), "platform": report.get("platform"),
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
                "reading": "not measured" if mean is None or not isinstance(interval, list)
                           else ("lower" if -interval[0] < 0 else "higher" if -interval[1] > 0 else "no evidence"),
            })  # fmt: skip
    return rows


def fmt(value, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def markdown(rows: list[dict], digests: dict[str, str]) -> str:
    lines = ["# OC-SAC tracker: outcomes and training signals", "",
             f"Scanned {datetime.now():%Y-%m-%d %H:%M}. Every value is read from the report named in its row. "
             "d is OC-SAC minus the comparator in expected failure rate; negative means OC-SAC fails less. "
             "Dev and val rows are diagnostics; only a preregistered test-tier score is a result.", "",
             "| report | tier | platform | classes | decisions | seeds | settings | noise | vs | OC-SAC fail | vs fail | d (95%) | reading | "
             "learned oc/vs | H_class oc/vs | alpha oc/vs | regret oc/vs | curve oc q/h/end |",
             "|" + "---|" * 18]  # fmt: skip
    for r in rows:
        oc, other = r["oc-sac"], r["comparator_row"]
        settings = "; ".join(f"{k} {' '.join(v)}" for k, v in r["settings"].items() if v)
        curve = oc.get("learning_curve") or {}
        lines.append("| " + " | ".join([
            r["report"], fmt(r["tier"]), fmt(r["platform"]), fmt(r["class_sizes"]), fmt(r["quarters"]), fmt(r["seeds"]), settings,
            fmt(r["noise"], 1), r["comparator"], fmt(oc.get("failure_mean")), fmt(other.get("failure_mean")),
            f"{fmt(r['d_mean'], 5)} +/- {fmt(r['d_ci95'], 5)}", r["reading"],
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
