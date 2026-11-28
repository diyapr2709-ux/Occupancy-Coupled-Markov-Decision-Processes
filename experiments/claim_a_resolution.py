"""The resolution r that Claim A's sentence_inconclusive names, from the scored files and the preregistration alone.

    python experiments/claim_a_resolution.py runs/claim_a/<slug>/ --prereg preregistrations/<slug>.yaml

r = c * SD* / Delta_min. The constant c is read from the committed preregistration's
sentence_inconclusive ("the resolution on D was c SD* / Delta_min = r"). SD* and Delta_min
are read from the descriptives.json that experiments/claim_a_descriptives.py wrote in the
scored folder: spread_transfer.dev_map_largest_cell_sd and delta.delta_min. The preregistration
derives c SD* / Delta_min as an upper bound on the resolution of D under its assumptions
(detectable_effect, assumptions), so the file records r as that bound, not as a measured
interval width. Writes resolution.json next to descriptives.json; an existing file is never
rewritten. Run only after `claim_a_gate.py score` and claim_a_descriptives.py.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

from claim_a_gate import ROOT, committed_unmodified, file_hash

SENTENCE = r"the resolution on D was ([0-9]+\.[0-9]+) SD\* / Delta_min = r"


def resolution_constant(prereg_text: str) -> float:
    """The constant c of sentence_inconclusive; refuses unless the sentence names it exactly once."""
    found = re.findall(SENTENCE, " ".join(prereg_text.split()))
    if len(found) != 1:
        raise ValueError(f"the preregistration names the resolution constant {len(found)} times, not once")
    return float(found[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scored", type=Path, help="the runs/claim_a/<slug>/ folder claim_a_gate.py score wrote")
    parser.add_argument("--prereg", type=Path, required=True)
    args = parser.parse_args()
    if args.scored.resolve().name != args.prereg.stem:
        parser.error(f"{args.scored} is not the scored folder of {args.prereg.name}")
    if not committed_unmodified(args.prereg):
        parser.error(f"{args.prereg} is not committed and unmodified")
    try:
        constant = resolution_constant(args.prereg.read_text(encoding="utf-8"))
    except ValueError as exc:
        parser.error(str(exc))
    descriptives_path = args.scored / "descriptives.json"
    descriptives = json.loads(descriptives_path.read_text(encoding="utf-8"))
    sd_star = float(descriptives["spread_transfer"]["dev_map_largest_cell_sd"])
    delta_min = float(descriptives["delta"]["delta_min"])
    if not (math.isfinite(sd_star) and math.isfinite(delta_min) and sd_star > 0 and delta_min > 0):
        parser.error(f"SD* {sd_star} and Delta_min {delta_min} must be finite and positive")
    out = args.scored / "resolution.json"
    if out.exists():
        parser.error(f"{out} exists; nothing under runs/ is rewritten")
    r = constant * sd_star / delta_min
    result = {
        "r": r,
        "kind": "upper bound on the resolution of D under the preregistration's assumptions, not a measured interval width",
        "formula": "r = constant * SD* / Delta_min",
        "constant": constant,
        "constant_source": f"{args.prereg.as_posix()} sentence_inconclusive",
        "sd_star": sd_star,
        "sd_star_source": "descriptives.json spread_transfer.dev_map_largest_cell_sd",
        "delta_min": delta_min,
        "delta_min_source": "descriptives.json delta.delta_min",
        "delta_min_lines": descriptives["delta"]["lines_with_interior_crossing"],
        "prereg_sha256": file_hash(args.prereg),
        "descriptives_sha256": file_hash(descriptives_path),
    }
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"r = {r} = {constant} x SD* {sd_star} / Delta_min {delta_min}; an upper bound under the preregistration's assumptions")
    print(f"written {out.resolve().relative_to(ROOT.resolve()).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
