"""A-acc's settings draw from a public randomness value (arena/2026-12-07-claim-a-next-outcome.md, Q3).

    python experiments/claim_a_acc_draw.py runs/claim_a_acc_design/lattice_seed20261205.json \\
        --randomness <hex of the beacon value> --sums-sha256 <SHA-256 of the committed pre-draw SHA256SUMS> \\
        --source "<beacon, round or pulse>" --out runs/claim_a_acc_design

The seed is SHA-256(randomness bytes || SHA-256 bytes of the pre-draw SHA256SUMS), read as one integer, so the draw is
fixed by a value nobody knew when the predictions were committed and is tied to exactly those predictions. The 14
unspent settings are taken from the lattice file's `unspent_ascending` list, after its SHA-256 matches LATTICE_SHA256;
nothing else of the lattice file is used and nothing under runs/ is rescanned. They are permuted with
numpy.random.default_rng(seed). The design (n, k) is fixed before the draw by experiments/claim_a_acc_prefix_gate.py;
the test takes the first k settings of this permutation, and the freeze-time gate may only extend it in this order.
Writes a new draw file (never overwrites) with the inputs, the seed and the permutation.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LATTICE_SHA256 = "81e7d4047b535b65aed34073e0194fafe20a83778528b259d39b7a8773b66f2e"


def draw_seed(randomness_hex: str, sums_sha256_hex: str) -> int:
    """The integer value of SHA-256(randomness || pre-draw SHA256SUMS digest); both arguments are hex strings."""
    digest = bytes.fromhex(sums_sha256_hex)
    if len(digest) != 32:
        raise ValueError("the pre-draw digest must be a SHA-256 (64 hex characters)")
    return int(hashlib.sha256(bytes.fromhex(randomness_hex) + digest).hexdigest(), 16)


def permuted(unspent: list[dict], seed: int) -> list[dict]:
    order = np.random.default_rng(seed).permutation(len(unspent))
    return [unspent[i] for i in order]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("lattice", type=Path)
    parser.add_argument("--randomness", required=True, help="the beacon value, hex")
    parser.add_argument("--sums-sha256", required=True, help="SHA-256 of the committed pre-draw SHA256SUMS, hex")
    parser.add_argument("--source", required=True, help="which beacon and which round or pulse the value is")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    found = hashlib.sha256(args.lattice.read_bytes()).hexdigest()
    if found != LATTICE_SHA256:
        parser.error(f"the lattice file's SHA-256 {found} is not the pinned {LATTICE_SHA256}")
    unspent = json.loads(args.lattice.read_text(encoding="utf-8"))["unspent_ascending"]
    try:
        seed = draw_seed(args.randomness, args.sums_sha256)
    except ValueError as exc:
        parser.error(str(exc))
    order = permuted(unspent, seed)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = {"written": stamp, "lattice": str(args.lattice), "lattice_sha256": found, "source": args.source, "randomness": args.randomness,
           "pre_draw_sums_sha256": args.sums_sha256, "seed": str(seed), "permutation": order}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"draw_{stamp}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(out, handle, indent=1)
        handle.write("\n")
    for i, s in enumerate(order, 1):
        print(f"{i:2d}. kappa {s['kappa']}, delta {s['delta']}, horizon {s['horizon']}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
