"""The A-acc sigma grid (pending/2026-11-30-claim-a-next-test-design.md, E5) and the secondary margin (E6).

    python experiments/claim_a_acc_grid.py

Half-octave steps from 0.025 to 1.6, 13 positive values plus 0: sigma_k = 0.025 * 2^(k/2) for k = 0..12, rounded to
three decimals so that the sweep's --sigmas and a report's recorded sigmas are the same floats. The scorer censors
crossings to [0.025, 1.6]. The secondary, descriptive margin is a quarter octave, log(2) / 4, half the grid step; it is
fixed by the grid and enters no verdict. Prints the grid and the margin as JSON.
"""

import json
import math
import sys

STEP_OCTAVES = 0.5
FLOOR = 0.025
STEPS = 12  # 0.025 * 2^6 = 1.6
SECONDARY_MARGIN = math.log(2.0) / 4.0


def half_octave_grid(floor: float = FLOOR, steps: int = STEPS) -> tuple[float, ...]:
    """0 followed by floor * 2^(k/2), k = 0..steps, each rounded to three decimals."""
    return (0.0, *(round(floor * 2.0 ** (STEP_OCTAVES * k), 3) for k in range(steps + 1)))


SIGMA_GRID = half_octave_grid()
LOW, HIGH = SIGMA_GRID[1], SIGMA_GRID[-1]


def main() -> int:
    sys.stdout.write(json.dumps({"sigmas": list(SIGMA_GRID), "censoring": [LOW, HIGH], "cells_per_setting": 20 * len(SIGMA_GRID),
                                 "secondary_margin": SECONDARY_MARGIN, "secondary_margin_note": "log(2) / 4, a quarter octave; descriptive only"},
                                indent=1) + "\n")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
