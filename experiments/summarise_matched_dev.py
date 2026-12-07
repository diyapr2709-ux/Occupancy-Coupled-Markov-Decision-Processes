"""Print the matched-temperature reading of dev training reports, one line per report and noise level.

For each report passed on the command line and each noise level in its summary, prints both agents' expected
failure rate with its 95% half-width, runs learned, and the paired OC-SAC minus SAC difference with its
95% t half-width, the two-level bootstrap interval, the interquartile mean, the probability that an OC-SAC
run fails less and the number of seeds where it does. The reading follows the rule fixed in
decisions/2026-12-05.md: "lower" or "higher" only when the paired t-interval excludes 0, "no evidence"
otherwise. Two qualifiers follow the reading without changing it: "comparison with a non-learning agent" when
either agent learned on fewer than half its runs, and "borderline" when the two-level bootstrap interval (which also
resamples the evaluation episodes) disagrees with the t-interval on excluding 0. Every value is read from the report;
nothing is recomputed. The text is written under runs/dev_protocol/ as a new file so the printout can be cited.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def reading(mean: float, half: float) -> str:
    if mean + half < 0:
        return "lower"
    if mean - half > 0:
        return "higher"
    return "no evidence"


def qualifiers(oc: dict, sa: dict, mean: float, half: float, bootstrap: list[float] | None) -> list[str]:
    out = []
    if any(2 * agent["runs_learned"] < agent["runs"] for agent in (oc, sa)):
        out.append("comparison with a non-learning agent")
    if bootstrap is not None and (bootstrap[0] > 0 or bootstrap[1] < 0) != (mean - half > 0 or mean + half < 0):
        out.append("borderline: t-interval and two-level bootstrap disagree")
    return out


def main(paths: list[str]) -> None:
    lines = []
    for p in paths:
        path = Path(p)
        report = json.loads(path.read_text())
        args = report.get("launch", {}).get("args", report.get("args", {}))
        label = " ".join(args.get("set", [])) + (" | oc-sac " + " ".join(args["set_oc_sac"]) if args.get("set_oc_sac") else "") + (
            " | sac " + " ".join(args["set_sac"]) if args.get("set_sac") else "")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{path.name}  sha256 {digest}  quarters {args.get('quarters')}  seeds {len(args.get('seeds', []))}  {label}")
        for sigma, s in report["summary"].items():
            oc, sa, d, pc = s["oc-sac"], s["sac"], s["oc-sac minus sac (paired by seed)"], s.get("paired comparison", {})
            lines.append(
                f"  noise {sigma}: oc-sac {oc['expected_failure_rate']['mean']:.4f} +/- {oc['expected_failure_rate']['ci95']:.4f}"
                f" (learned {oc['runs_learned']}/{oc['runs']}, diverged {oc['diverged']}); sac {sa['expected_failure_rate']['mean']:.4f}"
                f" +/- {sa['expected_failure_rate']['ci95']:.4f} (learned {sa['runs_learned']}/{sa['runs']}, diverged {sa['diverged']});"
                f" paired d {d['mean']:+.5f} +/- {d['ci95']:.5f} t95, two-level bootstrap {pc.get('two_level_bootstrap_ci95_of_mean_difference')},"
                f" IQM {pc.get('iqm_of_difference')}, P(oc-sac fails less) {pc.get('probability_oc_sac_fails_less')},"
                f" oc-sac lower on {pc.get('seeds_where_oc_sac_fails_less')} seeds -> {reading(d['mean'], d['ci95'])}"
                + "".join(f" [{q}]" for q in qualifiers(oc, sa, d["mean"], d["ci95"], pc.get("two_level_bootstrap_ci95_of_mean_difference"))))
    text = "\n".join(lines) + "\n"
    out = ROOT / "runs" / "dev_protocol" / f"matched_dev_{datetime.now():%Y%m%d_%H%M%S}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as handle:  # never overwrite anything under runs/
        handle.write(text)
    sys.stdout.write(text + f"written {out.relative_to(ROOT)}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
