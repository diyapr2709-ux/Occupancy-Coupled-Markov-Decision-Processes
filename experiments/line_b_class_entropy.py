"""Each agent's mean evaluation class entropy in line B's reports, printed beside the score as a descriptive secondary.

    python experiments/line_b_class_entropy.py runs/train/<report>.json ...

Class entropy is a run's evaluation policy entropy over drugs minus its within-class part (policy_entropy["action"] -
policy_entropy["within_class"], written by experiments/train_agent.py), so it is the entropy of the policy's class
masses. On one-hot C the long-run effect of drawing one drug per quarter depends on class masses only (the Claim S
proposition, a proposition with numerical verification on dev), so this is the quantity any sampling benefit acts
through. Per report, agent and noise level: the mean over the runs that completed, its 95% Student-t interval, and the
number of runs. Diverged runs carry no evaluation entropy and are counted, not imputed. Nothing here is a verdict.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import t_interval  # noqa: E402


def class_entropy(report: dict) -> list[dict]:
    rows = []
    for variant in sorted({run["variant"] for run in report["runs"]}):
        for sigma in sorted({run["sigma"] for run in report["runs"]}):
            runs = [run for run in report["runs"] if run["variant"] == variant and run["sigma"] == sigma]
            values = [run["policy_entropy"]["action"] - run["policy_entropy"]["within_class"] for run in runs if "policy_entropy" in run]
            row = {"variant": variant, "sigma": sigma, "runs": len(runs), "completed": len(values)}
            if len(values) >= 2:
                ci = t_interval(values)
                row |= {"mean": ci["mean"], "ci95": [ci["mean"] - ci["half_width"], ci["mean"] + ci["half_width"]]}
            elif values:
                row |= {"mean": values[0], "ci95": None}
            rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        print(f"{path.name}: seeds {report['args']['seeds'][0]}-{report['args']['seeds'][-1]}, descriptive")
        for row in class_entropy(report):
            interval = "" if row.get("ci95") is None else f", 95% interval [{row['ci95'][0]:.4f}, {row['ci95'][1]:.4f}]"
            mean = "no completed run" if "mean" not in row else f"mean class entropy {row['mean']:.4f} nats{interval}"
            print(f"  {row['variant']:>6} noise {row['sigma']:g}: {mean}, {row['completed']} of {row['runs']} runs completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
