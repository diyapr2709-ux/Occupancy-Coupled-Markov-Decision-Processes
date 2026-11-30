# Claim A, second held-out test: exploratory scoring of crude kappa-aware variants

**EXPLORATORY. Post hoc, on test data.** This folder scores alternative theories against the test data of Claim A's
second held-out test, after that test's preregistered verdict was already final. It is not a preregistered analysis. It
cannot change that verdict, which is the one in runs/claim_a/2026-11-29-claim-a-second-family/primary.json. The verdict
fields (`verdict_d5`, `verdict`, `verdict_vs_null`) in each score_*.json here apply the D5 rule and the margin rule to a
variant, not to Claim A. The `sentence` field is the text experiments/claim_a2_score.py prints for the preregistered test
whatever predictions it is given, and it does not describe these variants.

## Question

Would kappa-aware theories that are quantitatively wrong also pass the same test (D5, against the same null, on the
same 40 lines and the same two reports)? If they do, the test cannot tell an accurate closure from a crude one.

## Variants, and when they were fixed

Every placement comes from predictions/claim-a-2026-11-29/stage3_table.json; none was computed here. That table was
written in the same stage3_predict.py run as predictions/claim-a-2026-11-29/predictions.json, from which
predictions_heldout.json was filtered. That run took place on 2026-11-29 between 19:39Z and 19:45Z
(predictions/claim-a-2026-11-29/README.md). The table is listed in that directory's SHA256SUMS and was committed at
0bc2c79 (2026-11-29T15:09:51-05:00). Both phase reports record git commit 39b1916, which descends from 0bc2c79, and the
table's SHA-256 at 39b1916 is the same. The variants were therefore fixed before the test data existed. Only the
2026-11-29 table holds the family settings (kappa 0.8, delta 0.05 and 0.1, horizon 40), 40 rows. The 2026-11-28 stage-3
table holds none of them.

Definitions: predictions/claim-a-2026-11-28/stage3/stage3_predict.py lines 79-80, and stage3.md in that directory
(section 3, "range"; section 5).

- gain_x0.6, gain_x0.75, gain_x1.25, gain_x1.5: the table's `sens` field, in that order. Each is the placed crossing
  when the closure's noise gain g(sigma) = F_greedy(0) - F_greedy(sigma) is scaled by that factor.
- nofold: the table's `nofold` field. It is the placed crossing with the greedy closure run without the folded-variance
  correction (F_greedy_nofold, computed at sigma 0.2, 0.4 and 0.8; F_greedy at the other sigmas).
- control_unscaled: the table's `placed` field. This is the unscaled closure, that is the preregistered theory, built by
  the same route as a check on the builder. Its score_control_unscaled.json equals primary.json in every field except
  `predictions`, the input path.

## Conversion to the predictions format

The table's values are already placed, clamped to [0.025, 0.8]. Both reports measure the grid
{0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8}, so these are also the scorer's clamps. Each value is written as a numeric
sigma_star, which the scorer's own placement leaves unchanged. It is rounded to 4 decimals, as stage3_predict.py rounded
the crossings it wrote. sign_at_max_sigma is -1 for a line placed at 0.8 and +1 otherwise. The scorer does not read the
sign when sigma_star is numeric. Every other field, the line order and the layout (indent 1, sorted keys, LF, trailing
newline) are copied from predictions_heldout.json. The builder checks the table against the held-out file for all 40
lines before writing: same keys, unscaled pred rounded to 4 decimals equal to sigma_star, same sign, and placed equal to
the scorer's placement of the held-out prediction.

## Builder script

build_variants.py was kept in a session scratch directory outside the repository and run with -I. Its SHA-256 is
155cd693d3b3b1b0f943441ee90daa052a16d69b3862b4f171c75eeb2032dc2f. Content:

```python
"""Write one predictions file per stage-3 sensitivity variant, on the 40 lines of Claim A's second held-out test.

    python -I build_variants.py <predictions_heldout.json> <stage3_table.json> <out_dir>

Each variant's crossing for a line is read from stage3_table.json, which stage3_predict.py wrote before any run at
these settings. Its "sens" field holds the placed crossing with the closure's noise gain g(sigma) scaled by 0.6, 0.75,
1.25 and 1.5, in that order, and its "nofold" field holds the placed crossing of the no-fold variant. Its "placed" field
(the unscaled closure) is also written, as a control. Scored, the control must reproduce the committed primary score,
which shows that this conversion is the one the scorer sees.

The table's values are already placed, that is clamped to [0.025, 0.8], which are the scorer's clamps for this grid.
They are therefore written as numeric sigma_star, which the scorer's own placement leaves unchanged. They are rounded to
4 decimals, as stage3_predict.py rounded the crossings it wrote. Both clamps have 4 decimals, so rounding then clamping
gives the same value as clamping then rounding. sign_at_max_sigma is -1 for a line placed at 0.8 and +1 otherwise,
because the crossing rule only yields a crossing below 0.8 when the last sign is +1. The scorer does not read the sign
when sigma_star is numeric. Every other field, the line order and the layout are copied from predictions_heldout.json.
Files are opened in exclusive-create mode, so nothing is overwritten.
"""

import hashlib
import json
import sys
from pathlib import Path

LOW, HIGH = 0.025, 0.8
KEY = ("kappa", "delta", "horizon", "delay", "lam")
GAINS = (0.6, 0.75, 1.25, 1.5)  # stage3_predict.py: sens = [... for f in (0.6, 0.75, 1.25, 1.5)]


def scorer_place(sigma_star, sign):
    """score_phase_predictions.line_error's placement of a predicted crossing on this grid."""
    if sigma_star is None:
        return LOW if sign == 1 else HIGH
    return min(max(sigma_star, LOW), HIGH)


def variant_values(row: dict) -> dict:
    values = {f"gain_x{g}": v for g, v in zip(GAINS, row["sens"], strict=True)}
    values["nofold"] = row["nofold"]
    values["control_unscaled"] = row["placed"]
    return values


def main() -> int:
    heldout_path, table_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if not out_dir.is_dir():
        raise SystemExit(f"{out_dir} does not exist; create it first")
    heldout = json.loads(heldout_path.read_text(encoding="utf-8"))
    table = json.loads(table_path.read_text(encoding="utf-8"))
    rows = {tuple(r[k] for k in KEY): r for r in table}
    lines = heldout["lines"]
    keys = [tuple(line[k] for k in KEY) for line in lines]
    if len(lines) != 40 or len(set(keys)) != 40 or any(k not in rows for k in keys):
        raise SystemExit("the held-out lines are not 40 distinct lines of the table")
    for line, k in zip(lines, keys):
        row = rows[k]
        if len(row["sens"]) != len(GAINS):
            raise SystemExit(f"line {k}: sens has {len(row['sens'])} entries, not {len(GAINS)}")
        if (None if row["pred"] is None else round(row["pred"], 4)) != line["sigma_star"] or row["sign"] != line["sign_at_max_sigma"]:
            raise SystemExit(f"line {k}: the table's unscaled crossing is not the held-out prediction")
        if round(row["placed"], 4) != scorer_place(line["sigma_star"], line["sign_at_max_sigma"]):
            raise SystemExit(f"line {k}: the table's placed crossing is not the scorer's placement of the held-out prediction")
        for value in variant_values(row).values():
            if not LOW <= value <= HIGH:
                raise SystemExit(f"line {k}: value {value} lies outside [{LOW}, {HIGH}]")
    for name in variant_values(rows[keys[0]]):
        out_lines = []
        for line, k in zip(lines, keys):
            value = round(variant_values(rows[k])[name], 4)
            out_lines.append({**line, "sigma_star": value, "sign_at_max_sigma": -1 if value == HIGH else 1})
        spec = {**heldout, "lines": out_lines}
        if set(spec) != set(heldout) or [{k: v for k, v in o.items() if k not in ("sigma_star", "sign_at_max_sigma")} for o in out_lines] != [
            {k: v for k, v in o.items() if k not in ("sigma_star", "sign_at_max_sigma")} for o in lines
        ]:
            raise SystemExit("output layout differs from predictions_heldout.json")
        text = json.dumps(spec, indent=1, sort_keys=True) + "\n"
        dst = out_dir / f"predictions_{name}.json"
        with open(dst, "x", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        changed = sum(o["sigma_star"] != round(scorer_place(i["sigma_star"], i["sign_at_max_sigma"]), 4) for o, i in zip(out_lines, lines))
        print(f"{hashlib.sha256(text.encode('utf-8')).hexdigest()}  {dst.as_posix()}  ({len(out_lines)} lines, {changed} placed differently from the held-out prediction)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

## Commands

These were run from the repository root on 2026-11-29 at about 20:47-20:48 local time (-05:00), at HEAD 3467854, with
experiments/claim_a2_score.py, experiments/score_phase_predictions.py and experiments/sweep_phase_diagram.py equal to
HEAD. The interpreter was .venv/bin/python (Python 3.12.13, numpy 2.5.4).

First, a dry run wrote the six predictions files and score_control_unscaled.json to a scratch folder outside the
repository. The control matched primary.json in every field except `predictions`. Then
`test ! -e runs/claim_a/2026-11-29-claim-a-second-family-exploratory` was checked, the SHA-256 of every file in
runs/claim_a/2026-11-29-claim-a-second-family/ was recorded, and the script below was run once with `bash run.sh`. S was
the session scratch directory holding build_variants.py. Its absolute path is left out below because it contains the
local account name. Afterwards the hashes of every file in runs/claim_a/2026-11-29-claim-a-second-family/ were unchanged,
and the only new files under runs/ were the ones in this folder. runs/ledger.txt gained one line during the run,
`2026-11-29T20:47:16|test|2026-11-29-sampling-closed-form`. That line came from a separate test-tier launch for that
preregistration in another session, not from these commands: none of them is a python experiments/train, compare or
sweep launch, which is what .claude/hooks/guard-tier.sh logs, and none passes --prereg.

```bash
#!/usr/bin/env bash
# Exploratory robustness check of Claim A's second held-out test, run from the repository root.
set -euo pipefail
set -o noclobber
S=/private/tmp/.../scratchpad/claima_explore   # session scratch directory, outside the repository; full path omitted
OUT=runs/claim_a/2026-11-29-claim-a-second-family-exploratory
FAM=runs/claim_a/2026-11-29-claim-a-second-family
mkdir "$OUT"
.venv/bin/python -I "$S/build_variants.py" "$FAM/predictions_heldout.json" predictions/claim-a-2026-11-29/stage3_table.json "$OUT"
for V in gain_x0.6 gain_x0.75 gain_x1.25 gain_x1.5 nofold control_unscaled; do
  .venv/bin/python experiments/claim_a2_score.py "$OUT/predictions_$V.json" \
    runs/phase/phase_20261129_155927_104299.json runs/phase/phase_20261129_155943_1100543.json \
    --null "$FAM/null.json" > "$OUT/score_$V.json"
done
```

This README was written afterwards, also under noclobber.

## Inputs, SHA-256

    6c182132d59389373382ba26bbc3b5cd29637fc64bb8ada9021e9cf3cf5a6f46  runs/claim_a/2026-11-29-claim-a-second-family/predictions_heldout.json
    c4be4b0da8fe3056871ec454cd1e945ca774353a2492cf5ea1993c1c2e1b61f8  runs/claim_a/2026-11-29-claim-a-second-family/null.json
    55e2003d315eae9d40023d7840369ebcb19b1a22cfbd6d4c1f36bafc88047415  runs/claim_a/2026-11-29-claim-a-second-family/primary.json
    b25452e73c664326acb007b26a0b1a64a614da3cccfeae1dd171099978903b4b  predictions/claim-a-2026-11-29/stage3_table.json
    23c6561e1dd063d4b5cd8a0eb644de40f85d663f21e37eb2a9f5f772f060aae5  runs/phase/phase_20261129_155927_104299.json
    a83fe817901586d80358475d254a15863a4b97c5abc7cd299f443fc55fa75470  runs/phase/phase_20261129_155943_1100543.json
    00878c5e04bf9be6481efe4244ed67f975d7bb08e89017568a377b7582dc505e  experiments/claim_a2_score.py
    53c2f6ca5d4ce115d09a984bcc6395f8f158df59fcce361abbafdbd86ae65624  experiments/score_phase_predictions.py
    5d964989fe715cc63ed30ea4a5bc22775e5c2fa093c1b826db41f497ac423bb8  experiments/sweep_phase_diagram.py

## Outputs in this folder, SHA-256

    44132127ecbb6a87201ea364c0377f26c4232866ebb3b0e83271fd8621c55b5c  predictions_control_unscaled.json
    ddf70d86b27269749ee2cc7b331d2681ecf2a1c572bbb53e8a0470a6068e5150  predictions_gain_x0.6.json
    dc1cc6c5a18741ace4e05d9e9647b32b752bb11479be63206f331b368d7e213a  predictions_gain_x0.75.json
    4903fa81510c2767697580a16cace60ac37934776809ab8b1b90e82f83d28aed  predictions_gain_x1.25.json
    6da8f1fd77465bccb9d247b008804a180bd2c4fbfaf4973f2322c5f5a19af928  predictions_gain_x1.5.json
    fd977c322e4c75711e894f8315b2df396c8166829158f75d5cf259a5cb642a60  predictions_nofold.json
    58d5c8a5a7e75e3bd6e1734d44d6cee0dcab5d3fdc53f834ad400bf4bd627a09  score_control_unscaled.json
    a45a7a6755e596183b8ef5e3a8b6c3693ea6bdc824c79975d7a70143e7726335  score_gain_x0.6.json
    884cb56fa3a46f64348459d171d0cb9e1a58df76f932f11354bafa59fa5b2d54  score_gain_x0.75.json
    ce6398e88db62a6aa1ab0b610e6588cc80f23dfe9a3c1cb8b63c099e2d0db281  score_gain_x1.25.json
    c8045e61eb6ca6c5798f713e5b5a0ff979e03ac77b6f87ae23c8e6e594337e21  score_gain_x1.5.json
    0a425b1c7586deac446361c36426bd0b97e9386903f2ecda35eff7bf90989bd3  score_nofold.json
