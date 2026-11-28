"""Turn stage3_results.json into predictions.json with the scorer's own crossing rule, plus sensitivity tables.

Same as stage2_predict.py except that the grid is the candidate file's {0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8},
so the scorer's clamps are 0.025 and 0.8, and the base setting (listed in the file for calibration only) is
printed but not written into predictions.json. No directions are written.
"""
import json
import math
import sys
import numpy as np

GRID = (0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)
LOW, HIGH = 0.025, 0.8
FINE = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8)


def crossing(sigmas, means, beyond=1):
    """Copied rule from score_phase_predictions.crossing."""
    nonzero = [(s, m) for s, m in zip(sigmas, means) if m != 0]
    if not nonzero:
        return None, 0
    last = int(np.sign(nonzero[-1][1]))
    before = [i for i, (_, m) in enumerate(nonzero) if np.sign(m) != beyond]
    if last != beyond or not before:
        return None, last
    (s0, m0), (s1, m1) = nonzero[before[-1]], nonzero[before[-1] + 1]
    zeros = [s for s, m in zip(sigmas, means) if m == 0 and s0 < s < s1]
    return float(zeros[0] if zeros else s0 + (s1 - s0) * m0 / (m0 - m1)), last


def place(c, sign):
    if c is None:
        return LOW if sign == 1 else HIGH
    return min(max(c, LOW), HIGH)


def contrast(rec, scale=1.0, nofold=False, grid=GRID):
    out = []
    for s in grid:
        if s == 0:
            out.append(-rec["G0"])
            continue
        fg = rec["F_greedy_nofold"][str(s)] if nofold and str(s) in rec["F_greedy_nofold"] else rec["F_greedy"][str(s)]
        gain = rec["F_greedy0"] - fg
        out.append(-rec["G0"] + scale * gain)
    return out


def confidence(placed, sens):
    """H: placed crossing within a factor 1.2 of every g-scaled placement; M: within sqrt 2; L: otherwise or above 0.2."""
    ratio = max(max(placed / v, v / placed) for v in sens)
    if placed > 0.2:
        return "L"
    if ratio <= 1.2:
        return "H"
    if ratio <= math.sqrt(2):
        return "M"
    return "L"


if __name__ == "__main__":
    src, settings_path, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    recs = json.load(open(src, encoding="utf-8"))
    cfg = json.load(open(settings_path, encoding="utf-8"))
    assert tuple(cfg["sigmas"]) == GRID
    base = (cfg["base"]["kappa"], cfg["base"]["delta"], cfg["base"]["horizon"])
    scored = [(s["kappa"], s["delta"], s["horizon"]) for s in cfg["settings"]]
    lines = []
    table = {}
    for key in [base] + scored:
        kappa, delta, H = key
        tag = "base, calibration only, not written" if key == base else "candidate"
        print(f"\nkappa {kappa} delta {delta} horizon {H}  ({tag})")
        print(" dly  lam     G0     C(.025)  C(.05)   C(0.1)   C(0.2)   C(0.4)   C(0.8)  | sig*grid placed | fine sig* | x0.6  x0.75 x1.25 x1.5 nofold | conf")
        for r in [r for r in recs if (r["kappa"], r["delta"], r["horizon"]) == key]:
            C = contrast(r)
            c, sg = crossing(GRID, C)
            cf, sgf = crossing(FINE, contrast(r, grid=FINE))
            sens = [place(*crossing(GRID, contrast(r, scale=f))) for f in (0.6, 0.75, 1.25, 1.5)]
            nf = place(*crossing(GRID, contrast(r, nofold=True)))
            pl = place(c, sg)
            conf = confidence(pl, sens)
            table[(kappa, delta, H, r["delay"], r["lam"])] = {"C": C, "pred": c, "placed": pl, "sign": sg, "sens": sens, "nofold": nf, "conf": conf, "G0": r["G0"]}
            if key != base:
                lines.append({"kappa": kappa, "delta": delta, "horizon": H, "delay": r["delay"], "lam": r["lam"],
                              "sigma_star": None if c is None else round(c, 4), "sign_at_max_sigma": sg})
            cs = "None" if c is None else f"{c:.3f}"
            cfs = "None" if cf is None else f"{cf:.3f}"
            print(f" {r['delay']:3d} {r['lam']:4.2f} {r['G0']:+.4f}  " + "  ".join(f"{v:+.4f}" for v in C[1:])
                  + f" | {cs:>6} {pl:.3f} | {cfs:>6} | " + " ".join(f"{v:.3f}" for v in sens) + f" {nf:.3f} | {conf}")
    pred = {"contrast": "planned_once_minus_greedy", "sign_beyond_crossing": 1, "lines": lines}
    # placed-crossing shifts relative to the base setting, per (delay, lam)
    print("\nlog shift of placed crossing, base -> setting (n lines, n positive, n zero, median, min, max)")
    for key in scored:
        sh = [math.log(table[(*key, d, lam)]["placed"] / table[(*base, d, lam)]["placed"]) for d in cfg["delays"] for lam in cfg["lams"]]
        print(f"  {key}: n {len(sh)}, pos {sum(s > 1e-9 for s in sh)}, zero {sum(abs(s) <= 1e-9 for s in sh)}, median {np.median(sh):+.3f}, min {min(sh):+.3f}, max {max(sh):+.3f}")
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(pred, fh, indent=1)
    with open(dst.replace("predictions.json", "stage3_table.json"), "w", encoding="utf-8") as fh:
        json.dump([{"kappa": k[0], "delta": k[1], "horizon": k[2], "delay": k[3], "lam": k[4], **v} for k, v in table.items()], fh, indent=1)
    print("wrote", dst, len(lines), "lines")
