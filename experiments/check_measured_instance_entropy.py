"""Design 2's pre-training check: on a measured instance, with OC-SAC's entropy taken through the source's own hard class
map, what does the drug-entropy space's tilt cost at matched temperatures? A mean-field computation, no agent.

    python experiments/check_measured_instance_entropy.py --instance maltas-wood-2019-efaecalis-15drug --out runs/cost_budget_check

For each entropy space (mechanism through the hard class map of the instance's class sizes, and drug) and each
temperature of the protocol's grid, the toy mean field (ocmdp.theory.mean_field, the instance's C, every other parameter
the toy's) is driven by the schedule of per-quarter drug shares that minimises mean failure - (alpha / 10) mean_t
H_space(p_t), from several starts (experiments/check_cost_budget_entropy.solve, with no cost and no budget). Reported per
cell: failure, and the shares' mean mechanism and drug entropy. The rule it is read under is in
decisions/2026-12-06-oc-sac-improvement.md ("Design 2"). Nothing here is a result.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_cost_budget_entropy import ALPHAS, QUARTERS, solve  # noqa: E402
from instances import load  # noqa: E402

from ocmdp.agents.oc_sac import hard_class_map  # noqa: E402
from ocmdp.envs.toy import ToyConfig  # noqa: E402
from ocmdp.theory.mean_field import MeanFieldModel  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    instance = load(args.instance)
    sizes = ",".join(str(n) for n in instance.class_sizes)
    matrix = tuple(tuple(float(v) for v in row) for row in instance.cross_resistance)
    model = MeanFieldModel(ToyConfig(cross_resistance=matrix, horizon_quarters=QUARTERS))
    state = model.initial_state()
    assignment = torch.tensor(hard_class_map(sizes, len(matrix)))
    costs = torch.zeros(len(matrix))
    cells = {f"{space} alpha {alpha}": solve(model, state, assignment, costs, 1.0, space, alpha) for space in ("mechanism", "drug") for alpha in ALPHAS}
    script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    lines = [f"Design 2 pre-training check on {args.instance}, class sizes {sizes} (rule: decisions/2026-12-06-oc-sac-improvement.md);"
             f" mean field, not a result; script sha256 {script}"]  # fmt: skip
    for alpha in ALPHAS:
        m, d = cells[f"mechanism alpha {alpha}"], cells[f"drug alpha {alpha}"]
        lines.append(f"  alpha {alpha}: mechanism space failure {m['failure_rate']:.5f} (H_mech {m['mechanism_entropy']:.3f}, H_drug {m['drug_entropy']:.3f});"
                     f" drug space failure {d['failure_rate']:.5f} (H_mech {d['mechanism_entropy']:.3f}, H_drug {d['drug_entropy']:.3f});"
                     f" drug minus mechanism {d['failure_rate'] - m['failure_rate']:+.5f}")  # fmt: skip
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    for suffix, body in ((".txt", text), (".json", json.dumps({"instance": args.instance, "class_sizes": sizes, "cells": cells, "script_sha256": script}, indent=2))):
        path = args.out / f"measured_instance_check_{stamp}{suffix}"
        if path.exists():
            raise FileExistsError(path)
        path.write_text(body, encoding="utf-8", newline="\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
