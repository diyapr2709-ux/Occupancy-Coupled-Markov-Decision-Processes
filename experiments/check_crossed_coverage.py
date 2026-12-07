"""Coverage of three 95% intervals for the mean of a paired seeds-by-episodes array, by simulation.

    .venv/bin/python experiments/check_crossed_coverage.py [--reps 1000]

The reports' paired differences form a crossed array (40 seeds x 10 evaluation episodes, every seed on the same
episodes). Three intervals are in use or proposed for its mean over seeds and episodes: the t-interval over seed means
(the pre-fixed dev reading; it holds the episodes fixed), the two-level bootstrap of experiments/train_agent.py
(seeds and episodes resampled independently, percentile interval), and the method-of-moments crossed interval with
Satterthwaite's degrees of freedom (experiments/crossed_design.py). This draws arrays from the crossed random-effects
model at three settings of the seed, episode and residual variances, chosen to resemble the logged cells (residual-
dominated as at noise 0.2, episode-dominated as at alpha 1 without noise, seed-dominated as at 12k), and prints each
interval's coverage of the true mean 0 and its mean width beside the true 95% width. A design check of the interval
methods, not a result about any agent. Output: a new text file under runs/results_critique/.
"""

import argparse
import hashlib
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_design import components  # noqa: E402
from stats import t_interval  # noqa: E402
from train_agent import two_level_bootstrap_ci95  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS, EPISODES = 40, 10
SETTINGS = {  # (seed, episode, residual) variances, the orders of magnitude of the logged 48k cells
    "residual-dominated (noise 0.2)": (1e-5, 1e-5, 4e-4),
    "episode-dominated (alpha 1, noise 0)": (1e-7, 5e-5, 6e-6),
    "seed-dominated": (3e-5, 1e-7, 3e-6),
}


def simulate(variances: tuple[float, float, float], reps: int, rng: np.random.Generator) -> dict:
    va, vb, ve = variances
    hits = {"t over seeds": 0, "crossed (moments)": 0, "two-level bootstrap": 0}
    widths = {k: 0.0 for k in hits}
    for rep in range(reps):
        d = rng.normal(0, math.sqrt(va), (SEEDS, 1)) + rng.normal(0, math.sqrt(vb), (1, EPISODES)) + rng.normal(0, math.sqrt(ve), (SEEDS, EPISODES))
        t = t_interval(d.mean(axis=1))
        intervals = {
            "t over seeds": [t["mean"] - t["half_width"], t["mean"] + t["half_width"]],
            "crossed (moments)": components(d)["interval"],
            "two-level bootstrap": two_level_bootstrap_ci95(d, resamples=2000, seed=rep),
        }
        for name, (lo, hi) in intervals.items():
            hits[name] += lo <= 0.0 <= hi
            widths[name] += (hi - lo) / reps
    true_width = 2 * 1.959964 * math.sqrt(va / SEEDS + vb / EPISODES + ve / (SEEDS * EPISODES))
    return {"true_width": true_width, "coverage": {k: v / reps for k, v in hits.items()}, "mean_width": widths}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    lines = [f"Coverage of 95% intervals on a {SEEDS} x {EPISODES} crossed array (experiments/check_crossed_coverage.py); "
             "design check of interval methods, not a result", f"script sha256 {script}",
             f"reps {args.reps} per setting, generator seed {args.seed}, bootstrap 2000 resamples; Monte Carlo SE of a "
             f"coverage near 0.95 is about {math.sqrt(0.95 * 0.05 / args.reps):.3f}"]  # fmt: skip
    for name, variances in SETTINGS.items():
        out = simulate(variances, args.reps, rng)
        lines.append(f"{name}: variances seed/episode/residual {variances[0]:.0e}/{variances[1]:.0e}/{variances[2]:.0e}, "
                     f"true 95% width {out['true_width']:.6f}")  # fmt: skip
        for method, coverage in out["coverage"].items():
            lines.append(f"  {method}: coverage {coverage:.3f}, mean width {out['mean_width'][method]:.6f}")
    folder = ROOT / "runs" / "results_critique"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"coverage_{datetime.now():%Y%m%d_%H%M%S}.txt"
    text = "\n".join(lines) + "\n"
    with open(path, "x", encoding="utf-8") as handle:  # never overwrite anything under runs/
        handle.write(text)
    sys.stdout.write(text + f"written {path.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
