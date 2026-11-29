"""Score Claim A's second held-out test by its decision rule: D = E - E_null over the family's lines, one-sided at 0.0125.

    python experiments/claim_a2_score.py predictions.json runs/phase/<setting a>.json runs/phase/<setting b>.json --null null.json

The rule (arena/2026-11-29-claim-a-second-test-outcome.md, D5): pass if the upper bound of D's [1.25, 98.75] percentile
interval is below 0, fail if its lower bound is at or above 0 (a tie with the null fails), otherwise inconclusive; 10 000
resamples, seed 0. The level is half of 0.025 because the two Claim A tests form one Bonferroni family.

Everything is computed with experiments/score_phase_predictions.py's own functions (measured_lines, load_predictions,
median_error, _percentiles) on that scorer's resampling draws, so E and E_null on every resample are the ones it computes;
that file is not changed. The 95% fields (E, E_ci95, margin, verdict, E_null, E_minus_E_null_ci95, verdict_vs_null) equal
what it prints for the same inputs, bit for bit, and are descriptive here: E against the margin log sqrt 2 is secondary.
The output carries the joint reading's sentence, fixed before the test.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from score_phase_predictions import _percentiles, load_predictions, measured_lines, median_error

ALPHA = 0.0125  # one-sided, per Claim A test
PERCENTILES = [1.25, 98.75]  # 100 ALPHA and 100 (1 - ALPHA)
RESAMPLES = 10_000
SEED = 0
MARGIN = math.log(math.sqrt(2))
CANDIDATES = 18  # the settings the family was chosen from (experiments/claim_a_candidate_settings_2026-11-29.json)
SENTENCES = {  # the joint reading of both Claim A tests, by this test's verdict
    "pass": "The second of two preregistered held-out tests passed; the first was inconclusive.",
    "fail": "Refuted at the second family.",
    "inconclusive": "Not upheld in two preregistered tests.",
}
SELECTION = f"The second family was chosen from {CANDIDATES} candidate settings for theory-null disagreement."


def draws(episodes: int, resamples: int, seed: int) -> np.ndarray:
    """score_phase_predictions.score's resampling draws: the same generator, seed and call."""
    return np.random.default_rng(seed).integers(episodes, size=(resamples, episodes))


def bootstrap(lines: dict, episodes: int, predictions: dict, null: dict, beyond: int, resamples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """E and E_null on every resample, computed exactly as score_phase_predictions.score computes them."""
    boot_e, boot_null = [], []
    for idx in draws(episodes, resamples, seed):
        means = {k: lines[k][1][:, idx].mean(axis=1) for k in lines}
        boot_e.append(median_error(lines, means, predictions, beyond))
        boot_null.append(median_error(lines, means, null, beyond))
    return np.asarray(boot_e), np.asarray(boot_null)


def verdict(interval: list[float]) -> str:
    """D5: pass if the interval of D lies below 0, fail if its lower bound is at or above 0, otherwise inconclusive."""
    low, high = interval
    return "pass" if high < 0 else "fail" if low >= 0 else "inconclusive"


def sentence(outcome: str) -> str:
    return f"{SENTENCES[outcome]} {SELECTION}"


def score(lines: dict, episodes: int, predictions: dict, null: dict, beyond: int, resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    point = {k: lines[k][1].mean(axis=1) for k in lines}
    boot_e, boot_null = bootstrap(lines, episodes, predictions, null, beyond, resamples, seed)
    e, e_null = median_error(lines, point, predictions, beyond), median_error(lines, point, null, beyond)
    lo, hi = _percentiles(boot_e, [2.5, 97.5])
    diff = boot_e - boot_null
    ci95 = _percentiles(diff, [2.5, 97.5])
    interval = _percentiles(diff, PERCENTILES)
    outcome = verdict(interval)
    return {
        "E": e,
        "E_ci95": [float(lo), float(hi)],
        "margin": MARGIN,
        "verdict": "pass" if hi < MARGIN else "fail" if lo > MARGIN else "inconclusive",
        "E_null": e_null,
        "E_minus_E_null_ci95": ci95,
        "verdict_vs_null": verdict(ci95),
        "D": e - e_null,
        "alpha_one_sided": ALPHA,
        "D_percentiles": PERCENTILES,
        "D_interval": interval,
        "verdict_d5": outcome,
        "resamples": resamples,
        "seed": seed,
        "sentence": sentence(outcome),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("reports", type=Path, nargs="+", help="the family's runs/phase reports, one per setting")
    parser.add_argument("--null", type=Path, required=True, help="theory-free predictions in the same format")
    args = parser.parse_args()
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.reports]
    try:
        contrast = json.loads(args.predictions.read_text(encoding="utf-8"))["contrast"]
        lines, episodes = measured_lines(reports, contrast)
        _, beyond, predictions, _ = load_predictions(args.predictions, lines)
        null_contrast, null_beyond, null, _ = load_predictions(args.null, lines)
        if (null_contrast, null_beyond) != (contrast, beyond):
            raise ValueError(f"--null predicts {null_contrast!r} with sign {null_beyond}, not {contrast!r} with sign {beyond}")
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    result = score(lines, episodes, predictions, null, beyond)
    result.update(contrast=contrast, reports=[str(p) for p in args.reports], predictions=str(args.predictions), null=str(args.null))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
