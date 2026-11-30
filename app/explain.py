"""Explanation templates: every sentence the app shows under a number is one of these, filled with computed quantities.

Each template branches only on quantities it is given (the sign of a gap, whether an
interval excludes a comparison value, the seed count), never on a stored verdict. Failure
rates are probabilities; the Simulator shows them as percentages and gaps as percentage
points. Nothing here says "trend" or "promising": a gap whose interval includes zero is
reported as one the run cannot separate. A quantity that cannot be computed reads
"not measured".
"""

import math

NOT_MEASURED = "not measured"


def finite(*values) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def excludes(lo: float, hi: float, value: float = 0.0) -> bool:
    """Whether the closed interval [lo, hi] leaves `value` outside it."""
    return lo > value or hi < value


def point_digits(*values: float) -> int:
    """Decimals for percentage points: two, or more when the smallest non-zero magnitude would round to zero."""
    small = [abs(100.0 * v) for v in values if finite(v) and v != 0.0]
    if not small:
        return 2
    return min(4, max(2, 1 - math.floor(math.log10(min(small)))))


def pct(value: float, digits: int = 2) -> str:
    return f"{100.0 * value:.{digits}f}%" if finite(value) else NOT_MEASURED


def signed(value: float, digits: int) -> str:
    return f"{'−' if value < 0 else '+'}{abs(value):.{digits}f}"


def points(value: float, digits: int | None = None) -> str:
    digits = point_digits(value) if digits is None else digits
    return f"{abs(100.0 * value):.{digits}f} points"


def points_interval(lo: float, hi: float, digits: int | None = None) -> str:
    """A signed interval in percentage points, e.g. [−4.25, −4.23] points."""
    digits = point_digits(lo, hi) if digits is None else digits
    return f"[{signed(100.0 * lo, digits)}, {signed(100.0 * hi, digits)}] points"


def pct_interval(lo: float, hi: float, digits: int = 2) -> str:
    return f"[{100.0 * lo:.{digits}f}%, {100.0 * hi:.{digits}f}%]"


def nats(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f} nats" if finite(value) else NOT_MEASURED


def num(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if finite(value) else NOT_MEASURED


def num_interval(lo: float, hi: float, digits: int = 4) -> str:
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def signed_interval(lo: float, hi: float, digits: int = 4) -> str:
    return f"[{signed(lo, digits)}, {signed(hi, digits)}]"


def seeds(n: int) -> str:
    return f"{n} seed" if n == 1 else f"{n} seeds"


def separation(lo: float, hi: float, value: float = 0.0, what: str = "zero", subject: str = "this run") -> str:
    """The clause that closes a sentence about an interval against a comparison value."""
    if excludes(lo, hi, value):
        return f"excludes {what}"
    return f"includes {what}, so {subject} cannot separate them"


# ---------------------------------------------------------------------------- simulator summaries


def reference_sentence(label: str, mean: float, lo: float, hi: float, n: int) -> str:
    return (f"Under {label} the expected failure is {pct(mean)}, 95% t-interval {pct_interval(lo, hi)} over {seeds(n)}. "
            f"It is the reference: every paired difference in this run is measured against it.")


def paired_sentence(label: str, mean: float, ref_label: str, ref_mean: float, diff: float, lo: float, hi: float, n: int) -> str:
    """One policy's mean beside its paired difference to the reference, as in
    "Under Planner the expected failure is 34.66%, 4.24 points below Uniform mixing (38.91%); over 4 seeds the paired
    95% interval [−4.25, −4.23] points excludes zero."."""
    if diff == 0.0 and lo == 0.0 and hi == 0.0:
        return (f"Under {label} the expected failure is {pct(mean)}, the same as {ref_label} ({pct(ref_mean)}) on every one of the "
                f"{seeds(n)}: the two policies gave the same drugs here.")
    direction = "below" if diff < 0 else "above"
    digits = point_digits(diff)
    return (f"Under {label} the expected failure is {pct(mean, digits)}, {points(diff)} {direction} {ref_label} ({pct(ref_mean, digits)}); "
            f"over {seeds(n)} the paired 95% interval {points_interval(lo, hi)} {separation(lo, hi)}.")


def pair_sentence(a: str, b: str, diff: float, lo: float, hi: float, n: int) -> str:
    """One row of the pairwise table: a − b over paired seeds."""
    if diff == 0.0 and lo == 0.0 and hi == 0.0:
        return f"{a} and {b} have the same expected failure on all {seeds(n)}."
    lower, higher = (a, b) if diff < 0 else (b, a)
    return (f"{lower} is {points(diff)} below {higher}; the paired 95% interval of {a} − {b} over {seeds(n)}, "
            f"{points_interval(lo, hi)}, {separation(lo, hi)}.")


def ranking_sentence(groups: list[list[dict]], n: int) -> str:
    """Who is lowest, how many tie with it, and how far the next group sits."""
    if not groups:
        return NOT_MEASURED
    top = groups[0]
    if len(top) > 1:
        others = [item["label"] for item in top[1:]]
        joined = others[0] if len(others) == 1 else f"{', '.join(others[:-1])} and {others[-1]}"
        head = (f"{top[0]['label']} has the lowest mean expected failure, {pct(top[0]['mean'])}, and {joined} cannot be separated "
                f"from it: each paired 95% interval against it over {seeds(n)} includes zero.")
    else:
        head = f"{top[0]['label']} has the lowest expected failure, {pct(top[0]['mean'])} over {seeds(n)}."
    if len(groups) == 1:
        return head + " No policy in this run is separated from the leader."
    runner = groups[1][0]
    gap = runner["gap_to_leader"]
    return (f"{head} The next group, led by {runner['label']}, is {points(gap['mean'])} higher, paired 95% interval "
            f"{points_interval(gap['lo'], gap['hi'])}, which excludes zero.")


def failure_chart_finding(label: str, last: float, quarter: int, n_policies: int, lowest: bool) -> str:
    place = f"the lowest of {n_policies} policies" if lowest else f"not the lowest of {n_policies} policies"
    return f"{label} ends quarter {quarter} at {pct(last)} expected failure, {place}"


def summary_chart_finding(label: str, mean: float, tied: int) -> str:
    if tied > 1:
        return f"{label} has the lowest mean, {pct(mean)}, tied with {tied - 1} more on paired intervals"
    return f"{label} has the lowest mean expected failure, {pct(mean)}"


def resistance_finding(label: str, mechanism: int, value: float, quarter: int) -> str:
    return f"Under {label}, mechanism {mechanism} ends highest, at {pct(value)} resistance after quarter {quarter}"


def occupancy_finding(label: str, class_label: str, share: float, quarter: int) -> str:
    return f"Under {label}, {class_label} holds the largest occupancy share after quarter {quarter}, {pct(share)}"


# ---------------------------------------------------------------------------- counterfactuals


def counterfactual_sentence(label: str, setting: str, base: float, other: float, diff: float, lo: float, hi: float, n: int) -> str:
    """If the ward had <setting>, the policy's failure would be ...; branches on the sign and on the interval."""
    digits = point_digits(diff, lo, hi)
    head = f"If the ward had {setting}, expected failure under {label} would be {pct(other, digits)} instead of {pct(base, digits)}"
    if diff == 0.0 and lo == 0.0 and hi == 0.0:
        return f"{head}: unchanged on every one of the {seeds(n)}."
    if not excludes(lo, hi):
        return (f"{head}, a change of {signed(100.0 * diff, point_digits(diff, lo, hi))} points; the paired 95% interval over "
                f"{seeds(n)}, {points_interval(lo, hi)}, includes zero, so this run cannot separate the two settings.")
    direction = "lower" if diff < 0 else "higher"
    return f"{head}, {points(diff)} {direction}; the paired 95% interval over {seeds(n)}, {points_interval(lo, hi)}, excludes zero."


def counterfactual_finding(label: str, rows: list[dict]) -> str:
    measured = [r for r in rows if r.get("available")]
    if not measured:
        return NOT_MEASURED
    top = max(measured, key=lambda r: abs(r["diff"]["mean"]))
    d = top["diff"]
    direction = "lowers" if d["mean"] < 0 else "raises"
    return f"For {label}, {top['short']} {direction} expected failure most, by {points(d['mean'])}"


def attribution_sentence(label: str, final_failure: float, contributions: list[dict], quarter: int, n: int) -> str:
    """Names the mechanism whose reset to its initial resistance would remove the most of the final quarter's failure."""
    measured = [c for c in contributions if finite(c["mean"])]
    if not measured:
        return NOT_MEASURED
    top = max(measured, key=lambda c: c["mean"])
    if top["mean"] <= 0:
        return (f"In quarter {quarter} the expected failure under {label} is {pct(final_failure)}; no mechanism ends above its "
                f"initial resistance on average over {seeds(n)}, so no single reset lowers it.")
    total = sum(max(c["mean"], 0.0) for c in measured)
    return (f"In quarter {quarter} the expected failure under {label} is {pct(final_failure)}. Resetting mechanism {top['mechanism'] + 1} "
            f"to its initial resistance would lower it by {points(top['mean'])}, 95% interval {points_interval(top['lo'], top['hi'])} over "
            f"{seeds(n)}, the largest single-mechanism drop ({100.0 * top['mean'] / total:.0f}% of the sum of all single drops).")


def attribution_finding(contributions: list[dict]) -> str:
    measured = [c for c in contributions if finite(c["mean"])]
    if not measured:
        return NOT_MEASURED
    top = max(measured, key=lambda c: c["mean"])
    if top["mean"] <= 0:
        return "No mechanism's reset lowers the final quarter's failure"
    return f"Mechanism {top['mechanism'] + 1} dominates: resetting it lowers final-quarter failure by {points(top['mean'])}"


def diversity_sentence(h_drug: float, h_drug_max: float, h_class: float, h_class_max: float, h_occupancy: float, n: int) -> str:
    """Entropy over drugs against entropy over classes, each as a share of its own maximum."""
    head = (f"Mean entropy of the drugs given, over {seeds(n)}: {nats(h_drug)} over drugs (maximum {nats(h_drug_max)}) and "
            f"{nats(h_class)} over classes (maximum {nats(h_class_max)}); the occupancy entropy is {nats(h_occupancy)}.")
    if h_drug_max <= 0 or h_class_max <= 0:
        return head + " This instance has a single drug or a single class, so there is nothing to spread over."
    drug_share, class_share = h_drug / h_drug_max, h_class / h_class_max
    gap = class_share - drug_share
    if gap < -0.05:
        tail = (f"The mix reaches {100 * drug_share:.0f}% of the maximum over drugs but {100 * class_share:.0f}% over classes: "
                f"it spreads over drug names more than over mechanisms.")
    elif gap > 0.05:
        tail = (f"The mix reaches {100 * class_share:.0f}% of the maximum over classes but {100 * drug_share:.0f}% over drugs: "
                f"it spreads over mechanisms more than over drug names.")
    else:
        tail = (f"The mix reaches {100 * class_share:.0f}% of the maximum over classes and {100 * drug_share:.0f}% over drugs, "
                f"within 5 points of each other.")
    return f"{head} {tail}"


# ---------------------------------------------------------------------------- learned agents


def sensitivity_sentence(blocks: list[dict], states: int, n: int) -> str:
    measured = [b for b in blocks if finite(b["mean_abs_gradient"])]
    if len(measured) < 2:
        return NOT_MEASURED
    top = max(measured, key=lambda b: b["mean_abs_gradient"])
    low = min(measured, key=lambda b: b["mean_abs_gradient"])
    ratio = f", {top['mean_abs_gradient'] / low['mean_abs_gradient']:.1f} times" if low["mean_abs_gradient"] > 0 else ""
    return (f"Averaged over {states} states sampled from the rollouts of {seeds(n)}, the policy's drug probabilities move most with "
            f"the {top['label']} block (mean |∂π/∂o| {top['mean_abs_gradient']:.3g} per input){ratio} the least-used block, "
            f"{low['label']} ({low['mean_abs_gradient']:.3g}).")


def sensitivity_finding(blocks: list[dict]) -> str:
    measured = [b for b in blocks if finite(b["mean_abs_gradient"])]
    if not measured:
        return NOT_MEASURED
    top = max(measured, key=lambda b: b["mean_abs_gradient"])
    return f"The policy is most sensitive to its {top['label']} inputs, mean |∂π/∂o| {top['mean_abs_gradient']:.3g}"


def concentration_sentence(class_entropy: list[float], h_class_max: float, n: int) -> str:
    if not class_entropy:
        return NOT_MEASURED
    q_min = min(range(len(class_entropy)), key=lambda i: class_entropy[i]) + 1
    first, last = class_entropy[0], class_entropy[-1]
    if abs(last - first) < 0.005:
        change = f"stays near {nats(first)} from quarter 1 to quarter {len(class_entropy)}"
    else:
        change = f"{'falls' if last < first else 'rises'} from {nats(first)} in quarter 1 to {nats(last)} in quarter {len(class_entropy)}"
    return (f"Mean over {seeds(n)}, the policy's entropy over classes {change} (maximum {nats(h_class_max)}); it is lowest in "
            f"quarter {q_min}, at {nats(class_entropy[q_min - 1])}.")


def over_time_finding(class_label: str, mass: float, quarter: int) -> str:
    return f"{class_label} holds the most policy mass in quarter {quarter}, {mass:.2f}"


def local_counterfactual_sentence(rows: list[dict], quarter: int, bump: float) -> str:
    measured = [r for r in rows if finite(r["top_probability_before"], r["top_probability_after"])]
    if not measured:
        return NOT_MEASURED
    top = max(measured, key=lambda r: abs(r["change"]["mean"]))
    c = top["change"]
    verdict = separation(c["lo"], c["hi"], subject="these seeds")
    return (f"In quarter {quarter}, raising mechanism {top['mechanism'] + 1}'s observed resistance by {bump:g} changes the probability of "
            f"the policy's top class by {signed(c['mean'], 3)} (from {top['top_probability_before']:.3f} to "
            f"{top['top_probability_after']:.3f}), the largest change of any mechanism; its 95% interval over {seeds(c['n'])}, "
            f"{signed_interval(c['lo'], c['hi'], 3)}, {verdict}.")


def local_finding(rows: list[dict], bump: float) -> str:
    measured = [r for r in rows if finite(r["change"]["mean"])]
    if not measured:
        return NOT_MEASURED
    top = max(measured, key=lambda r: abs(r["change"]["mean"]))
    return f"Raising mechanism {top['mechanism'] + 1}'s resistance by {bump:g} moves the top-class probability most, {signed(top['change']['mean'], 3)}"


# ---------------------------------------------------------------------------- capabilities


def value_sentence(label: str, value: float, lo: float, hi: float, level: float, n: int, unit: str, digits: int = 4) -> str:
    return f"{label}: {num(value, digits)}, {level * 100:g}% interval {num_interval(lo, hi, digits)}, over n = {n} {unit}."


def versus_sentence(base_label: str, value: float, lo: float, hi: float, base_value: float, base_lo: float, base_hi: float,
                    digits: int = 4) -> str:  # fmt: skip
    """Against a baseline read from the same file, which holds no per-seed values: whether the two intervals overlap."""
    gap = value - base_value
    if gap == 0.0:
        return f"Versus {base_label} ({num(base_value, digits)}): equal."
    direction = "below" if gap < 0 else "above"
    if hi < base_lo or lo > base_hi:
        verdict = "the two intervals do not overlap"
    else:
        verdict = "the two intervals overlap and the file holds no per-seed values for a paired test, so it cannot separate them"
    return f"Versus {base_label} ({num(base_value, digits)}): {num(abs(gap), digits)} {direction}; {verdict}."


def versus_constant_sentence(constant_label: str, value: float, lo: float, hi: float, constant: float, level: float, digits: int = 4) -> str:
    gap = value - constant
    direction = "below" if gap < 0 else "above" if gap > 0 else "at"
    verdict = (f"its {level * 100:g}% interval excludes {constant:g}" if excludes(lo, hi, constant)
               else f"its {level * 100:g}% interval includes {constant:g}, so this file cannot separate them")  # fmt: skip
    return f"Versus {constant_label} ({constant:g}): {num(abs(gap), digits)} {direction}; {verdict}."


def versus_margin_sentence(constant_label: str, lo: float, hi: float, constant: float, margin: float, level: float, digits: int = 4) -> str:
    inside = constant - margin < lo and hi < constant + margin
    where = "lies inside" if inside else "is not inside"
    return (f"Versus {constant_label} with the preregistered margin ± {margin:g}: the {level * 100:g}% interval "
            f"{num_interval(lo, hi, digits)} {where} ({constant - margin:g}, {constant + margin:g}).")


def series_versus_sentence(label: str, base_label: str, below: int, separated: int, total: int) -> str:
    return (f"Versus {base_label} at the same σ: {label} is below it at {below} of {total} noise levels, and their intervals "
            f"do not overlap at {separated} of {total}.")


def headline_sentence(label: str, value: float, level: float, lo: float, hi: float, n: int, unit: str, digits: int = 4) -> str:
    return f"{label} is {num(value, digits)}; its {level * 100:g}% interval {num_interval(lo, hi, digits)} comes from n = {n} {unit}."


# ---------------------------------------------------------------------------- Claim B


def equivalence_sentence(mean: float, ci95: list, ci90: list, margin: float, n: int, iqm: float) -> str:
    """The primary paired difference against zero (95%) and against the margin (90%)."""
    against_zero = separation(ci95[0], ci95[1], subject="this test")
    inside = -margin < ci90[0] and ci90[1] < margin
    against_margin = f"lies inside ±{margin:g}, the preregistered margin" if inside else f"is not inside ±{margin:g}, the preregistered margin"
    return (f"The mean paired difference d = OC-SAC − SAC in expected failure rate is {signed(mean, 4)} over n = {n} seeds "
            f"(IQM {signed(iqm, 4)}). Its 95% interval {signed_interval(*ci95)} {against_zero}; its 90% interval "
            f"{signed_interval(*ci90)} {against_margin}.")


def difference_sentence(prefix: str, mean: float, ci95: list, n: int, iqm: float) -> str:
    return (f"{prefix}: mean d {signed(mean, 4)} over n = {n} seeds (IQM {signed(iqm, 4)}); its 95% interval "
            f"{signed_interval(*ci95)} {separation(ci95[0], ci95[1], subject='these seeds')}.")


def agent_sentence(agent: str, noise: str, mean: float, ci: list, iqm: float, runs: int, learned: int, diverged: int,
                   share: float, share_ci: list) -> str:  # fmt: skip
    share_part = (f"it reaches {share:.3f} of the replanner's gain over uniform mixing, 95% interval {num_interval(share_ci[0], share_ci[1], 3)}, "
                  f"which {'excludes' if excludes(share_ci[0], share_ci[1], 1.0) else 'includes'} 1, the replanner's own share")  # fmt: skip
    return (f"{agent} at noise {noise}: expected failure {mean:.4f}, 95% interval {num_interval(ci[0], ci[1])}, IQM {iqm:.4f}, over "
            f"{runs} runs, {learned} of which learned and {diverged} diverged; {share_part}.")


def class_entropy_sentence(agent: str, noise: str, arm: str, mean: float, lo: float, hi: float, done: int, total: int,
                           other: str | None, other_mean: float | None, other_lo: float | None, other_hi: float | None) -> str:  # fmt: skip
    head = f"{agent} at noise {noise}, {arm}: mean class entropy {mean:.4f} nats, 95% interval [{lo:.4f}, {hi:.4f}], {done} of {total} runs."
    if other is None:
        return head
    overlap = not (hi < other_lo or lo > other_hi)
    verdict = "the intervals overlap, so these runs cannot separate them" if overlap else "the intervals do not overlap"
    return f"{head} Versus {other} in the same arm ({other_mean:.4f} nats): {verdict}."


# ---------------------------------------------------------------------------- board


def column_sentence(column: str, count: int, total: int) -> str:
    meaning = {"To do": "written but not yet approved", "In progress": "approved or launched, no report yet",
               "Review": "a report is present, not yet scored", "Done": "scored, or superseded by a later preregistration"}[column]  # fmt: skip
    return f"{count} of {total} tickets: {meaning}."


def ticket_sentence(reached: int, total: int, next_stage: str | None, waits_on: str, superseded_by: str | None) -> str:
    if superseded_by:
        return f"{reached} of {total} stages reached before {superseded_by} superseded it."
    if next_stage is None:
        return f"All {total} stages reached."
    return f"{reached} of {total} stages reached; next is {next_stage}, which waits on the {waits_on}."


# ---------------------------------------------------------------------------- pairwise table and ranking


def pairwise(results: list[dict], interval) -> list[dict]:
    """Every ordered pair of distinct policies: the paired difference a − b over seeds, its interval and whether it excludes zero.

    `results` carry key, label and per-seed expected failure rates; `interval` is the
    t-interval function (values -> mean, lo, hi, n). The table is antisymmetric by
    construction: the row (b, a) is the row (a, b) with the mean negated and the bounds
    negated and swapped.
    """
    rows = []
    for i, a in enumerate(results):
        for b in results[i + 1:]:
            d = [float(x) - float(y) for x, y in zip(a["per_seed"], b["per_seed"])]
            ci = interval(d)
            for first, second, sign in ((a, b, 1.0), (b, a, -1.0)):
                mean, lo, hi = (ci["mean"], ci["lo"], ci["hi"]) if sign > 0 else (-ci["mean"], -ci["hi"], -ci["lo"])
                rows.append({"a": first["key"], "b": second["key"], "a_label": first["label"], "b_label": second["label"], "mean": mean,
                             "lo": lo, "hi": hi, "n": ci["n"], "separated": excludes(lo, hi),
                             "sentence": pair_sentence(first["label"], second["label"], mean, lo, hi, ci["n"])})  # fmt: skip
    return rows


def ranking(results: list[dict], pairs: list[dict]) -> list[list[dict]]:
    """Policies in order of mean failure, grouped: a policy joins the group above it when its paired
    difference to that group's leader has an interval that includes zero."""
    lookup = {(row["a"], row["b"]): row for row in pairs}
    groups: list[list[dict]] = []
    for item in sorted(results, key=lambda r: r["mean"]):
        entry = {"key": item["key"], "label": item["label"], "mean": item["mean"]}
        if groups:
            row = lookup[(item["key"], groups[-1][0]["key"])]
            entry["gap_to_leader"] = {"mean": row["mean"], "lo": row["lo"], "hi": row["hi"]}
            if not row["separated"]:
                groups[-1].append(entry)
                continue
        groups.append([entry])
    for rank, group in enumerate(groups, start=1):
        for entry in group:
            entry["rank"] = rank
            entry["tied"] = len(group) > 1
    return groups
