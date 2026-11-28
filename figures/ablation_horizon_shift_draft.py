"""Fill the adopted rule's fixed sentences from the two ablation outputs, in the rule's order; writes Markdown. Formatting only, no computation.

    python figures/ablation_horizon_shift_draft.py <repository root> <output.md>
"""
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

root = Path(sys.argv[1])
cal = json.loads((root / "runs/ablation/2026-11-28-horizon-shift-calibration.json").read_text(encoding="utf-8"))
ana = json.loads((root / "runs/ablation/2026-11-28-horizon-shift.json").read_text(encoding="utf-8"))


def g(x: float) -> str:
    """3 significant figures, half up, on the value's shortest decimal representation; an exact 0 as 0; a minus sign as U+2212."""
    return _sig3(Decimal(repr(float(x))))


def _sig3(d: Decimal) -> str:
    if d == 0:
        return "0"
    r = d.quantize(Decimal(1).scaleb(d.adjusted() - 2), rounding=ROUND_HALF_UP)
    if r.adjusted() != d.adjusted():  # rounding carried into a new digit, as 9.995 to 10.0
        r = d.quantize(Decimal(1).scaleb(r.adjusted() - 2), rounding=ROUND_HALF_UP)
    return format(r, "f").replace("-", "−")


def iv(pair) -> str:
    return f"[{g(pair[0])}, {g(pair[1])}]"


def pct(x: float) -> str:
    """A percentage to 3 significant figures, half up, on the shortest decimal representation of the fraction; an exact 0 as 0%."""
    return f"{_sig3(Decimal(repr(float(x))) * 100)}%"


def rate(count: int, cp) -> str:
    return f"{count} ({pct(count / cal['replicates'])}; {pct(cp[0])}-{pct(cp[1])})"


h20, h80 = ana["horizons"]
out = ["**Ablation, exploratory, dev tier, not preregistered.**", "", "Values are given to 3 significant figures, rounded half up on each value's shortest decimal representation; an exact 0 is written as 0.", ""]

# the verdict sentences
for h in (h20, h80):
    hz = h["horizon"]
    t, lo_hi = h["T"], h["T_interval_97_5"]
    if h["verdict"] in ("larger", "smaller"):
        sent = (f"At horizon {hz} the crossings of planned_once_minus_greedy, placed as in Claim A, lay at {h['verdict']} sigma than at horizon 40, "
                f"on net over the 20 dev lines: T_{hz} = {g(t)}, 97.5% interval {iv(lo_hi)}, Bonferroni over two horizons.")
    else:
        sent = (f"At horizon {hz} the net shift T_{hz} of the placed crossings from horizon 40 was not distinguishable from 0 at 40 episodes: "
                f"T_{hz} = {g(t)}, 97.5% interval {iv(lo_hi)}, Bonferroni over two horizons. No resolution was computed, so this says nothing "
                f"about whether the derivation's horizon-40 assumption matters.")
        if h["failing_conditions"]:
            sent += " The interval excluded 0, but " + " and ".join(h["failing_conditions"]).replace("horizon h", f"horizon {hz}") + ", so no direction is stated."
    out += [f"**Horizon {hz}.** {sent}", ""]

# descriptive 1: U_h, followed by its calibration rates
out += ["**Descriptive 1.**", ""]
for h in (h20, h80):
    out.append(f"- U_{h['horizon']} = {g(h['U'])}, 95% marginal interval {iv(h['U_interval_95'])}, unadjusted, descriptive; no verdict; coverage not calibrated.")
out += ["", "U_h is sensitive to interpolated shifts below 0.1, which Claim A's placement treats as unresolved; it is reported because on 12 of the 13 "
        "floor lines U_h can register an interpolated move to smaller sigma, which T_h cannot register on any of the 13 floor lines.", "",
        "The zero-shift calibration's false-direction rates for U_h (an excluding 95% interval with U_h inside it), counts of 2000 with Clopper-Pearson 95% intervals:", "",
        "| ρ | coupling | U_h \"larger\" | U_h \"smaller\" |", "|---|---|---|---|"]  # fmt: skip
for r in cal["configurations"]:
    L, S = r["larger"], r["smaller"]
    out.append(f"| {g(r['rho'])} | {r['coupling']} | {rate(L['U_count'], L['U_clopper_pearson_95'])} | {rate(S['U_count'], S['U_clopper_pearson_95'])} |")
out.append("")

# descriptive 2: the 7 inside lines
out += ["**Descriptive 2.**", ""]
for h in (h20, h80):
    out.append(f"- At horizon {h['horizon']}, the mean log shift over the 7 lines inside at horizon 40 = {g(h['mean_s_inside_7'])}, 95% marginal interval "
               f"{iv(h['mean_s_inside_7_interval_95'])}, unadjusted, descriptive; no verdict; coverage not calibrated.")
out += ["", "These lines were selected on R40's point estimate, and the bootstrap does not repeat the selection. Most lines sit at the floor, so a line "
        "that was inside by noise tends to fall back, and the likely bias is towards smaller sigma.", ""]

# descriptive 3
out += ["**Descriptive 3.**", "",
        f"- the mean of log c_80 − log c_20 = {g(ana['mean_log_c80_minus_log_c20'])}, 95% marginal interval {iv(ana['mean_log_c80_minus_log_c20_interval_95'])}, "
        "unadjusted, descriptive; no verdict; coverage not calibrated.", ""]

# descriptives 4 and 5
out += ["**Descriptives 4 and 5.** Per-line values and placement counts, descriptive; no verdict; no claim about a single line. "
        "The s intervals are 95% marginal, unadjusted, descriptive.", "",
        "| delay | lam | c_40 | c_20 | s_20 [95%] | same edge at 20 | s_20 interval exactly [0, 0] | c_80 | s_80 [95%] | same edge at 80 | s_80 interval exactly [0, 0] |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
c40 = {(r["delay"], r["lam"]): r["c_40"] for r in ana["c_40_per_line"]}
by = {h["horizon"]: {(r["delay"], r["lam"]): r for r in h["per_line"]} for h in ana["horizons"]}


def yn(flag: bool) -> str:
    return "yes" if flag else "no"


for key in c40:
    a, b = by[20][key], by[80][key]
    out.append(f"| {key[0]} | {key[1]} | {g(c40[key])} | {g(a['c_20'])} | {g(a['s'])} {iv(a['s_interval_95'])} | {yn(a['placed_alike_point'])} | "
               f"{yn(a['interval_exactly_zero'])} | {g(b['c_80'])} | {g(b['s'])} {iv(b['s_interval_95'])} | {yn(b['placed_alike_point'])} | {yn(b['interval_exactly_zero'])} |")
pc = ana["placement_counts_40"]
out += ["", f"Placement counts: at horizon 40, {pc['at_0.1']} at 0.1, {pc['inside']} inside, {pc['at_0.4']} at 0.4; "
        f"at horizon 20, {h20['placement_counts']['at_0.1']}, {h20['placement_counts']['inside']}, {h20['placement_counts']['at_0.4']}; "
        f"at horizon 80, {h80['placement_counts']['at_0.1']}, {h80['placement_counts']['inside']}, {h80['placement_counts']['at_0.4']}.", ""]  # fmt: skip

# the standing paragraph, with its calibration table as part of it
cfg = {(round(r["rho"], 4), r["coupling"]): r for r in cal["configurations"]}
ends = [(0.5, c) for c in ("independent", "partial", "same")] + [(2.0, c) for c in ("independent", "partial", "same")]
med = ", ".join(g(cfg[k]["rho_obs_median"]) for k in ends)
share = ", ".join(pct(cfg[k]["rho_obs_share_outside_gate"]) for k in ends)
out += ["**Standing paragraph.**", "",
        "Ablation, exploratory, dev tier, not preregistered. These are 20 dev lines at kappa 0.1, delta 0.05, class sizes 2 2, on rtx-1, which is matched by "
        "label only. The replication unit is the evaluation episode; the same 40 are shared by all three horizons. Crossings are placed as in Claim A, censored "
        "to [0.1, 0.4]. At horizon 40, 13 of the 20 lines sit at the 0.1 floor, where a move to smaller sigma cannot register, and lines moving in opposite "
        f"directions cancel. {h20['placed_alike_point_k']} of the 20 lines at horizon 20 and {h80['placed_alike_point_k']} at horizon 80 were placed at the same "
        f"censored edge, 0.1 or 0.4, at both horizons in the point estimate, and {h20['zero_interval_m']} and {h80['zero_interval_m']} had a 95% marginal "
        "interval of s of exactly [0, 0]. The interval carries episode noise only. There is one planner run per cell at each horizon, and the planner's fixed "
        "budget and seed-0 starts are not matched across horizons. Coverage is not established. The zero-shift calibration's false-direction rates for "
        "\"larger\" and \"smaller\", over 14 configurations of 2000 replicates, were those in the table that follows, which is part of this paragraph. That check "
        "catches miscalibration of about 2.5 times nominal or more only. It assumes the rate is monotone in ρ and in correlation between grid points, and it "
        "resamples the horizon-40 map where the real analysis holds it fixed. The noise ratio at horizon 20, approximately noise against the slope at the "
        f"horizon-40 brackets, was ρ_obs = {g(h20['gate']['rho_obs'])} over {h20['gate']['usable_lines']} gate lines, and the gate "
        f"{'passed' if h20['gate']['passes'] else 'failed'}; at horizon 80 it was ρ_obs = {g(h80['gate']['rho_obs'])} over {h80['gate']['usable_lines']} gate "
        f"lines, and the gate {'passed' if h80['gate']['passes'] else 'failed'}. In the calibration at ρ = 0.5 and at ρ = 2, for the couplings independent, "
        f"partial and same in that order, ρ_obs had medians {med}, and {share} of replicates fell outside [0.5, 2]. The median across-horizon correlation was "
        f"{g(h20['correlation_c'])} at horizon 20 and {g(h80['correlation_c'])} at horizon 80. T_20 and T_80 share the horizon-40 map. Runs that learned: not "
        "applicable, planner only.", "",
        "| ρ | coupling | \"larger\": count of 2000 (rate; Clopper-Pearson 95%) | \"smaller\" | ρ_obs median | outside [0.5, 2] |", "|---|---|---|---|---|---|"]  # fmt: skip
for r in cal["configurations"]:
    L, S = r["larger"], r["smaller"]
    out.append(f"| {g(r['rho'])} | {r['coupling']} | {rate(L['count'], L['clopper_pearson_95'])} | {rate(S['count'], S['clopper_pearson_95'])} | "
               f"{g(r['rho_obs_median'])} | {pct(r['rho_obs_share_outside_gate'])} |")
out += ["", f"A direction is withheld at both horizons if its count exceeds 50 of 2000 in any configuration. Withheld: \"larger\" "
        f"{'yes' if cal['withhold']['larger'] else 'no'}, \"smaller\" {'yes' if cal['withhold']['smaller'] else 'no'}."]
Path(sys.argv[2]).write_text("\n".join(out) + "\n", encoding="utf-8")
