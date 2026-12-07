"""Per-seed view of a paired comparison: is a mean difference spread over seeds or carried by a few?

    .venv/bin/python experiments/per_seed_tails.py REPORT --base oc-sac --other sac [--other mech-sac ...]

For each noise level of a training or comparator report and each other agent, prints the per-seed paired differences
(other minus base, each the mean over the evaluation episodes) sorted, their median and interquartile mean, and the
seeds whose difference lies more than three median absolute deviations from the median; and for each agent the
quantiles (0, 0.25, 0.5, 0.75, 1) of its per-seed share of the every-quarter replanner's gain over uniform, the
quantity "runs learned" thresholds at 0.5. Every value is read from the report's runs and baselines. Output: a new
text file under runs/results_critique/, headed by the SHA-256 of the report and of this script.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPLANNER = "oracle[replans every quarter]"


def per_seed(report: dict, variant: str, sigma: float) -> dict[int, float]:
    return {r["seed"]: float(np.mean(r["expected_failure_rate"])) for r in report["runs"]
            if r["variant"] == variant and float(r["sigma"]) == sigma and "diverged" not in r}  # fmt: skip


def baseline_mean(report: dict, sigma: float, name: str) -> float:
    return float(np.mean(report["baselines"][str(sigma)][name]["expected_failure_rate"]))


def iqm(values: np.ndarray) -> float:
    v = np.sort(values)
    cut = int(0.25 * v.size)
    return float(v[cut : v.size - cut].mean())


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report")
    parser.add_argument("--base", default="oc-sac")
    parser.add_argument("--other", nargs="+", default=["sac"])
    args = parser.parse_args(argv)
    path = Path(args.report)
    raw = path.read_bytes()
    report = json.loads(raw)
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    lines = [f"Per-seed tails (experiments/per_seed_tails.py); dev diagnostic, not a result", f"script sha256 {script}",
             f"{path.name} sha256 {hashlib.sha256(raw).hexdigest()}"]  # fmt: skip
    for sigma in sorted({float(r["sigma"]) for r in report["runs"]}):
        uniform, replanner = baseline_mean(report, sigma, "uniform"), baseline_mean(report, sigma, REPLANNER)
        lines.append(f"noise {sigma}: uniform {uniform:.4f}, replanner {replanner:.4f}")
        for variant in [args.base] + args.other:
            rates = np.array(list(per_seed(report, variant, sigma).values()))
            share = (uniform - rates) / (uniform - replanner)
            quantiles = " ".join(f"{q:.3f}" for q in np.quantile(share, [0, 0.25, 0.5, 0.75, 1]))
            lines.append(f"  {variant}: {rates.size} runs, share of the replanner's gain quantiles {quantiles}; "
                         f"runs above 0.5 (learned): {int(np.sum(share > 0.5))}")  # fmt: skip
        base = per_seed(report, args.base, sigma)
        for other in args.other:
            runs = per_seed(report, other, sigma)
            seeds = sorted(set(base) & set(runs))
            d = np.array([runs[s] - base[s] for s in seeds])
            median = float(np.median(d))
            mad = float(np.median(np.abs(d - median)))
            # with a MAD of 0 (most seeds tie exactly) every seed off the median is a tail
            far = [(s, v) for s, v in zip(seeds, d) if abs(v - median) > (3 * mad if mad > 0 else 1e-12)]
            ordered = " ".join(f"{v:+.4f}" for v in np.sort(d))
            lines.append(f"  {other} minus {args.base}: n {d.size}, mean {d.mean():+.5f}, median {median:+.5f}, IQM {iqm(d):+.5f}; "
                         f"beyond 3 MAD of the median: {', '.join(f'seed {s} {v:+.4f}' for s, v in far) or 'none'}")  # fmt: skip
            lines.append(f"    sorted: {ordered}")
    out = ROOT / "runs" / "results_critique"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"tails_{path.stem}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    text = "\n".join(lines) + "\n"
    with open(target, "x", encoding="utf-8") as handle:  # never overwrite anything under runs/
        handle.write(text)
    sys.stdout.write(text + f"written {target.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
