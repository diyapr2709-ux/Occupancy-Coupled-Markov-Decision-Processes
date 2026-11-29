"""Line B's test score: the tuned contrast and the matched arms' attribution, from the test report of every arm the val selection launched.

    python experiments/score_line_b.py --selection runs/val_selection/selection_<L*>.txt --prereg preregistrations/<file>.yaml \
        runs/train/<test report>.json ...

The rules are those of arena/2026-11-28-line-b-prereg-open-fields-outcome.md ("Adopted composite",
D1, D4 and D6), arena/2026-11-24-design-outcome.md (section 1, "Matched arm") and
decisions/2026-11-29.md ("Adversarial review of the line-B design, before val"), m = 0.01. The
inputs are the printout of experiments/val_selection.py, whose last line is its result as JSON
(the arms, their seed blocks and configurations, the platform fingerprint, the bias bound, the
resolution and the pins), the primary arm's preregistration, and one test report per launched
arm. Every check runs before any value is computed, and any failure refuses with exit 1:
  - the preregistration carries one `score_line_b_sha256:` line equal to this script's SHA-256
    and to the one the val selection pinned, and one `val_commit:` line naming the val
    reports' commit, and the primary arm's report names this preregistration (its SHA-256);
  - every launched arm's report is present, once, and no other; each is a clean test-tier
    c-given launch of its own preregistration at class sizes (8, 5, 4, 2, 1), noise 0 and 0.2,
    the default delay and lam and the selection's episode count, on exactly its arm's seeds,
    each agent at its arm's configuration and at the val settings shared by both agents (L*
    among them), with one run per (agent, noise, seed), no pairing defect, and every job on the
    selection's platform fingerprint with the full canary; the arms share their evaluation
    episodes and baselines (to 1e-12).

Floor (D4), first and from the test baselines alone: at noise 0, uniform mixing minus the
every-quarter replanner must be at least 2m = 0.02; below it line B is "not tested" and no
difference is computed.

Primary (D6, H-tuned): per test seed of the primary arm, d = OC-SAC minus SAC in the stochastic
policy's expected failure rate at noise 0, each agent at its val selection, a diverged run taking
the pooled worst over both agents (max(uniform, the worst completed run of either agent at that
noise level), decisions/2026-11-26.md). On the two-sided 95% t-interval of mean d: "lower" if its
upper end is below 0, "higher" if its lower end is above 0; otherwise "equivalent" if the 90%
interval lies inside (-m, m); otherwise "inconclusive"; "lower" or "higher" with the 90% interval
inside the margin reads "lower, by less than m" or "higher, by less than m". Lower means OC-SAC
fails less. "Lower" or "higher", in either form, also needs the two-sided paired sign-flip
randomisation test of the per-seed d (sign_flip) to reject at the t-interval's level, 0.05; where
the t-interval excludes 0 and the sign-flip test does not reject, the verdict is "inconclusive" and
the verdict line names the reason (decisions/2026-11-29.md, "Claim B literature pass": t-intervals
over-reject under the skew the pooled-worst imputation can give d). The sign-flip test is exact
over all 2^n sign vectors when n <= 16, and otherwise uses 100 000 random sign vectors at seed 0.
"Equivalent" is refused unless the val selection's bias bound passed (max_i B_i >= m, read from
its result; otherwise the verdict is "not tested") and unless both agents diverged on at most
a(n) = max(1, floor(n / 10)) of the n test seeds (otherwise "inconclusive": the pooled-worst
imputation sets d = 0 on such a seed); the count is printed. A verdict whose 90%
interval lies inside the margin, where both agents' lower 95% bounds on their mean share of the
replanner's gain at noise 0 reach 0.9, says "both near the reference". The verdict line carries
the selection's flags: selections that differ in critic construction, any selection step 1 did
not qualify, and "entropy against effectively none". Each verdict is printed as its fixed
sentence (VERDICT_SENTENCES), with the rider "at L*, whose convergence is resolved to 0.05 of
the replanner's gain, coarser than m" where the val selection found 0.05 (U - R) / m above 1.

Secondary: the same difference at noise 0.2, with its 95% and 90% intervals and no verdict word
(L* is qualified at noise 0 only), and each agent's share of the every-quarter replanner's gain.

References: beside the two agents at each noise level, the tuned-cycling and myopic-greedy
policies the reports already evaluate on the same episodes, with the same interval (over the
evaluation episodes, each one deterministic policy) and runs-learned summary.

Matched arms (D1): in each launched companion arm both agents train at one agent's selection, so
its d isolates the entropy space, including its range, at that configuration. Each arm's
two-sided paired t-test of mean d against 0 enters a Holm step-down at 5% across the launched
arms (one arm alone is tested at 5%). The attribution is read only after a "lower" or "higher"
tuned verdict: "due to the entropy space, including its range" if every launched arm is rejected
with the tuned contrast's sign; otherwise "equivalent in the entropy space, including its range"
if every launched arm's 90% interval lies inside (-m, m); otherwise "the entropy space, including
its range, and the temperature level not separated". An arm not launched is named with the
selection's reason; a matched arm whose configuration step 1 did not qualify carries that flag
into its verdict line.

Beside every mean: its interval, the interquartile mean, and for a difference the probability of
improvement (that a run of OC-SAC fails less than a run of SAC, over all pairs of runs) and for an
agent the runs that learned (more than half the replanner's gain over uniform; a diverged run has
not learned) with a Clopper-Pearson 95% interval; in an agent's own statistics a diverged run
takes max(uniform, that agent's own worst completed run). The printout starts with this script's
SHA-256, lists every input's, and ends with the result as one JSON line.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from stats import _incomplete_beta, equivalent, t_interval
from train_agent import CONDITIONS, PER_AGENT_FIELDS, REPLANNER, REPORT_SCHEMA, VARIANTS, iqm, pairing_defects, probability_of_improvement
from val_selection import (BASELINE_TOLERANCE, CONFIGURATION_KEYS, INSTANCE, MARGIN, RIDER, SELECTABLE, SIGMAS, _cell, difference, floor_check,
                           floor_line, paired_values, t_cdf)  # fmt: skip

LEVEL = 0.05  # each two-sided test, and the family-wise level of the matched arms' Holm step-down
SIGN_FLIP_EXACT_MAX_N = 16  # up to 2^16 sign vectors the sign-flip test enumerates them all
SIGN_FLIP_DRAWS = 100_000  # random sign vectors above that
SIGN_FLIP_SEED = 0
NEAR_REFERENCE = 0.9  # D4: the lower 95% bound on both agents' share of the replanner's gain above which an equivalence says so
TREATMENT_COST = ("at equal treatment cost: not tested; every policy gives one drug per quarter by construction and no drug cost is modelled "
                  "(D6); the claim's wording is the owner's")  # fmt: skip
REFERENCES = {"tuned cycling": "tuned-rotation[", "myopic greedy": "greedy"}  # a name ending in "[" is a prefix: the period and phase follow
COMPARATOR = "drug-entropy SAC tuned at parity, on (8, 5, 4, 2, 1)"  # the claim's bound (decisions/2026-11-29.md, "Claim generality")
# One fixed sentence per verdict, as the draft preregistration states them; {than} is COMPARATOR followed by "at L*", or by the rider
VERDICT_SENTENCES = {
    "lower": "OC-SAC's stochastic policy fails less than {than}: the 95% interval of the mean paired difference in expected failure rate lies below 0.",
    "lower, by less than m": ("OC-SAC's stochastic policy fails less than {than}, by less than m = 0.01: the 95% interval of the mean paired difference "
                              "in expected failure rate lies below 0 and its 90% interval inside (-0.01, 0.01)."),
    "higher": "OC-SAC's stochastic policy fails more than {than}: the 95% interval of the mean paired difference in expected failure rate lies above 0.",
    "higher, by less than m": ("OC-SAC's stochastic policy fails more than {than}, by less than m = 0.01: the 95% interval of the mean paired difference "
                               "in expected failure rate lies above 0 and its 90% interval inside (-0.01, 0.01)."),
    "equivalent": ("OC-SAC and {than}, are equivalent within m = 0.01 in the stochastic policy's expected failure rate: the 90% interval of the mean "
                   "paired difference lies inside (-0.01, 0.01) and its 95% interval contains 0."),
    "inconclusive": ("OC-SAC against {than} is inconclusive: the 95% interval of the mean paired difference in expected failure rate contains 0 and "
                     "its 90% interval is not inside (-0.01, 0.01), or that 95% interval excludes 0 and the paired sign-flip test does not reject "
                     "at 0.05, or an equivalence was refused."),
    "not tested": ("OC-SAC against {than} is not tested: a preregistered condition for the test does not hold (U - R at least 2m at noise 0 on the "
                   "val and the test baselines; max_i B_i at least m at the val selections)."),
}  # fmt: skip


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        sys.exit(1)


def _name(report: dict) -> str:
    return Path(report["_path"]).name


def selection_result(text: str) -> dict:
    """The val selection's result from its printout's last line; refused unless it set the test arms."""
    lines = [line for line in text.splitlines() if line.strip()]
    result = json.loads(lines[-1]) if lines else {}
    if result.get("failed") is not False or not result.get("arms"):
        raise ValueError("the val selection printout must end with a result that did not fail and set the test arms")
    return result


def check_prereg(text: str, own: str, selection: dict) -> None:
    """Refuse unless the preregistration pins this scorer, as the val selection did, and names the val reports' commit."""
    scorer = re.findall(r"^score_line_b_sha256:\s*([0-9a-f]{64})\s*$", text, re.M)
    commit = re.findall(r"^val_commit:\s*([0-9a-f]{7,40})\s*$", text, re.M)
    if len(scorer) != 1 or len(commit) != 1:
        raise ValueError("the preregistration must carry one `score_line_b_sha256:` line (64 hex digits) and one `val_commit:` line (7 to 40 hex digits)")
    if scorer[0] != own:
        raise ValueError(f"this scorer's SHA-256 {own} is not the preregistered {scorer[0]}")
    if selection.get("score_line_b_sha256") != own:
        raise ValueError(f"this scorer's SHA-256 {own} is not the {selection.get('score_line_b_sha256')} the val selection pinned")
    if not str(selection.get("val_commit") or "").startswith(commit[0]):
        raise ValueError(f"the val reports' commit {selection.get('val_commit')} is not the preregistered val_commit {commit[0]}")


def clopper_pearson(k: int, n: int, level: float = 0.95) -> list[float]:
    """The exact two-sided interval of a binomial proportion k / n, from beta quantiles found by bisection on I_x(a, b)."""
    tail = (1.0 - level) / 2.0

    def quantile(p: float, a: float, b: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2.0
            lo, hi = (mid, hi) if _incomplete_beta(mid, a, b) < p else (lo, mid)
        return (lo + hi) / 2.0

    return [0.0 if k == 0 else quantile(tail, k, n - k + 1), 1.0 if k == n else quantile(1.0 - tail, k + 1, n - k)]


def check_reports(reports: list[dict], selection: dict) -> dict[str, dict]:
    """Arm name -> its one test report, after every check that reads no outcome."""
    launched = [arm for arm in selection["arms"] if arm["launched"]]
    by_seeds = {tuple(sorted(arm["seeds"])): arm for arm in launched}
    found: dict[str, dict] = {}
    for report in reports:
        name, args, cfg = _name(report), report["args"], report["sac_config"]
        if report.get("report_schema") != REPORT_SCHEMA:
            raise ValueError(f"{name} has report schema {report.get('report_schema')}, not {REPORT_SCHEMA}")
        if args["tier"] != "test" or report.get("condition") != SELECTABLE:
            raise ValueError(f"{name} must be a test-tier {SELECTABLE} launch")
        if tuple(report["class_structure"]["class_sizes"]) != INSTANCE or tuple(args["sigmas"]) != SIGMAS:
            raise ValueError(f"{name} must train at class sizes {list(INSTANCE)} and noise {list(SIGMAS)}")
        if args["delay"] is not None or args["lam"] is not None:
            raise ValueError(f"{name} must use the default delay and lam")
        if args["episodes"] != selection["test"]["episodes"]:
            raise ValueError(f"{name} evaluates on {args['episodes']} episodes, not the selection's {selection['test']['episodes']}")
        if report["git"]["dirty"] is not False:
            raise ValueError(f"{name} ran from uncommitted code")
        if not report.get("prereg_sha256"):
            raise ValueError(f"{name} names no preregistration")
        arm = by_seeds.get(tuple(sorted(args["seeds"])))
        if arm is None:
            raise ValueError(f"{name} trains on seeds that are not the block of any launched arm")
        if arm["arm"] in found:
            raise ValueError(f"two reports for arm {arm['arm']}: {_name(found[arm['arm']])} and {name}")
        for variant in VARIANTS:
            if cfg[variant]["entropy"] != VARIANTS[variant]["entropy"] or cfg[variant]["drug_embedding"] != CONDITIONS[SELECTABLE]:
                raise ValueError(f"{name}: {variant} trained in another entropy space or drug embedding than its own")
            if {k: cfg[variant][k] for k in PER_AGENT_FIELDS} != arm["configuration"][variant]:
                raise ValueError(f"{name}: {variant} trained at {({k: cfg[variant][k] for k in PER_AGENT_FIELDS})}, not arm {arm['arm']}'s "
                                 f"{arm['configuration'][variant]}")  # fmt: skip
            if {k: v for k, v in cfg[variant].items() if k not in CONFIGURATION_KEYS and k != "entropy"} != selection["shared_settings"]:
                raise ValueError(f"{name}: {variant}'s shared settings (length, learning rates, buffer, network) are not val's")
        defects = sorted(set(report["pairing_defects"]) | set(pairing_defects(report["runs"])))
        if defects:
            raise ValueError(f"{name} has pairing defects: {defects}")
        expected = sorted((variant, sigma, seed) for variant in VARIANTS for sigma in SIGMAS for seed in arm["seeds"])
        if sorted((run["variant"], run["sigma"], run["seed"]) for run in report["runs"]) != expected:
            raise ValueError(f"{name} must hold exactly one run per agent, noise level and seed of its arm")
        fingerprints = {report["platform_fingerprint"]} | {run["host"]["fingerprint"]["platform_fingerprint"] for run in report["runs"]}
        if fingerprints != {selection["platform_fingerprint"]}:
            raise ValueError(f"{name}: the launch and its jobs must run on the val selection's platform fingerprint and no other")
        if any(run["host"]["fingerprint"]["arithmetic_canary"]["size"] != "full" or not run["fingerprint_matches_launch"] for run in report["runs"]):
            raise ValueError(f"{name}: a job ran with a reduced arithmetic canary or off its launch's fingerprint")
        found[arm["arm"]] = report
    missing = [arm["arm"] for arm in launched if arm["arm"] not in found]
    if missing:
        raise ValueError(f"no report for arm {', '.join(missing)}: the score is computed only from the report of every launched arm")
    first = found["primary"]
    for report in found.values():
        if tuple(report["evaluation_episode_seeds"]) != tuple(first["evaluation_episode_seeds"]):
            raise ValueError(f"{_name(report)} and {_name(first)} differ in evaluation episodes")
        for sigma in SIGMAS:
            for baseline in ("uniform", REPLANNER):
                a = np.asarray(first["baselines"][str(sigma)][baseline]["expected_failure_rate"])
                b = np.asarray(report["baselines"][str(sigma)][baseline]["expected_failure_rate"])
                if a.shape != b.shape or np.max(np.abs(a - b)) > BASELINE_TOLERANCE:
                    raise ValueError(f"baselines {baseline} at noise {sigma} differ between {_name(first)} and {_name(report)}")
    if len({report["prereg_sha256"] for report in found.values()}) != len(found):
        raise ValueError("two arms ran under one preregistration; each arm is its own")
    return found


def contrast(report: dict, sigma: float, seeds: list[int]) -> dict:
    """The paired difference OC-SAC minus SAC over the arm's seeds at one noise level, with its intervals, test and companions."""
    oc, sac = paired_values(report, report, sigma, seeds)
    out = difference(oc, sac)
    tost = equivalent(out["d"], MARGIN)
    n, sd = len(out["d"]), float(np.std(out["d"], ddof=1))
    p = 2.0 * (1.0 - t_cdf(abs(out["mean"]) / (sd / math.sqrt(n)), n - 1)) if sd > 0 else (0.0 if out["mean"] != 0 else 1.0)
    return out | {"n": n, "ci90": tost["ci90"], "inside_margin": tost["equivalent"], "p": p,
                  "probability_oc_sac_fails_less": probability_of_improvement(oc, sac), "seeds_oc_sac_lower": int(np.sum(np.asarray(out["d"]) < 0))}  # fmt: skip


def sign_flip(d: list[float]) -> dict:
    """Two-sided paired sign-flip randomisation test of mean d against 0: the share of sign vectors s with |sum(s d)| >= |sum(d)|.

    Under the null each seed's difference is symmetric about 0, so flipping its sign leaves the
    distribution of d unchanged. Up to n = SIGN_FLIP_EXACT_MAX_N every one of the 2^n sign vectors
    is enumerated and p is the exact share. Above it, SIGN_FLIP_DRAWS random sign vectors from
    numpy's default generator at SIGN_FLIP_SEED are drawn and the observed vector is counted among
    them, p = (1 + extreme draws) / (1 + draws), so p is never 0 and the test keeps its level. A
    statistic short of the observed one by at most 1e-10 times sum |d| counts as extreme, so that
    sums equal up to rounding are counted as ties.
    """
    values = np.asarray(d, dtype=float)
    n = len(values)
    observed = abs(float(values.sum()))
    tolerance = 1e-10 * float(np.abs(values).sum())
    if n <= SIGN_FLIP_EXACT_MAX_N:
        signs = 1.0 - 2.0 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
        extreme = int(np.sum(np.abs(signs @ values) >= observed - tolerance))
        return {"p": extreme / 2**n, "method": f"exact over all 2^{n} sign vectors", "vectors": 2**n}
    signs = np.random.default_rng(SIGN_FLIP_SEED).choice([-1.0, 1.0], size=(SIGN_FLIP_DRAWS, n))
    extreme = int(np.sum(np.abs(signs @ values) >= observed - tolerance))
    draws = f"{SIGN_FLIP_DRAWS:,}".replace(",", " ")
    return {"p": (1 + extreme) / (1 + SIGN_FLIP_DRAWS), "method": f"{draws} random sign vectors, seed {SIGN_FLIP_SEED}", "vectors": SIGN_FLIP_DRAWS}


def both_diverged(report: dict, sigma: float, seeds: list[int]) -> int:
    """The seeds on which both agents' runs diverged at one noise level, where the pooled-worst imputation sets d = 0."""
    diverged = [{run["seed"] for run in report["runs"] if run["variant"] == variant and run["sigma"] == sigma and "diverged" in run} for variant in VARIANTS]
    return len(set(seeds).intersection(*diverged))


def allowance(n: int) -> int:
    """a(n) = max(1, floor(n / 10)), the step-1 checker's allowance of diverged runs, here of seeds where both agents diverged."""
    return max(1, n // 10)


def sentence(verdict: str, coarse: bool) -> str:
    """The verdict's fixed sentence, with the rider where step 1 resolved convergence more coarsely than m."""
    return VERDICT_SENTENCES[verdict].format(than=f"{COMPARATOR}, {RIDER if coarse else 'at L*'}")


def tuned_verdict(c: dict) -> str:
    """D6's verdict word on one contrast's 95% and 90% intervals."""
    lo, hi = c["ci95"]
    if hi < 0:
        word = "lower"
    elif lo > 0:
        word = "higher"
    else:
        return "equivalent" if c["inside_margin"] else "inconclusive"
    return f"{word}, by less than m" if c["inside_margin"] else word


def agent_row(report: dict, variant: str, sigma: float, seeds: list[int]) -> dict:
    """One agent's own statistics at one noise level: mean over seeds, share of the replanner's gain, runs learned, diverged.

    Where the replanner does not fail less than uniform mixing the gain has no scale, so the
    share and the runs learned are not computed (None); the floor rules this out at noise 0.
    """
    values, learned, diverged = _cell(report, variant, sigma)
    base = report["baselines"][str(sigma)]
    uniform, replanner = float(np.mean(base["uniform"]["expected_failure_rate"])), float(np.mean(base[REPLANNER]["expected_failure_rate"]))
    rates = [values[seed] for seed in seeds]
    rate = t_interval(rates)
    out = {"mean": rate["mean"], "ci95": [rate["mean"] - rate["half_width"], rate["mean"] + rate["half_width"]], "iqm": iqm(rates), "runs": len(rates),
           "diverged": diverged, "share_of_replanner_gain": None, "share_ci95": None, "learned": None, "learned_ci95": None}  # fmt: skip
    if uniform > replanner:
        share = t_interval([(uniform - value) / (uniform - replanner) for value in rates])
        k = sum(learned.values())
        out |= {"share_of_replanner_gain": share["mean"], "share_ci95": [share["mean"] - share["half_width"], share["mean"] + share["half_width"]],
                "learned": k, "learned_ci95": clopper_pearson(k, len(rates))}  # fmt: skip
    return out


def reference_row(report: dict, prefix: str, sigma: float) -> dict:
    """A reference policy's statistics at one noise level, in an agent's terms: its interval is over the evaluation episodes, as one deterministic policy."""
    base = report["baselines"][str(sigma)]
    names = [name for name in base if name == prefix or (prefix.endswith("[") and name.startswith(prefix))]
    if len(names) != 1:
        raise ValueError(f"the report evaluates {len(names)} policies named {prefix!r} at noise {sigma}, not one")
    rates = [float(x) for x in base[names[0]]["expected_failure_rate"]]
    uniform, replanner = float(np.mean(base["uniform"]["expected_failure_rate"])), float(np.mean(base[REPLANNER]["expected_failure_rate"]))
    rate = t_interval(rates)
    out = {"name": names[0], "mean": rate["mean"], "ci95": [rate["mean"] - rate["half_width"], rate["mean"] + rate["half_width"]], "iqm": iqm(rates),
           "episodes": len(rates), "runs": 1, "diverged": 0, "share_of_replanner_gain": None, "share_ci95": None, "learned": None, "learned_ci95": None}  # fmt: skip
    if uniform > replanner:
        share = t_interval([(uniform - value) / (uniform - replanner) for value in rates])
        k = int((uniform - rate["mean"]) / (uniform - replanner) > 0.5)
        out |= {"share_of_replanner_gain": share["mean"], "share_ci95": [share["mean"] - share["half_width"], share["mean"] + share["half_width"]],
                "learned": k, "learned_ci95": clopper_pearson(k, 1)}  # fmt: skip
    return out


def holm(tests: dict[str, dict]) -> dict[str, dict]:
    """Holm's step-down at LEVEL over the arms' p-values: each arm's threshold and whether it is rejected."""
    out, open_ = {}, True
    for i, (name, c) in enumerate(sorted(tests.items(), key=lambda kv: kv[1]["p"])):
        threshold = LEVEL / (len(tests) - i)
        open_ = open_ and c["p"] <= threshold
        out[name] = {"threshold": threshold, "rejected": open_}
    return out


def matched_reading(tests: dict[str, dict], verdict: str) -> str | None:
    """The design outcome's attribution from the launched matched arms, read only after a "lower" or "higher" tuned verdict (None otherwise)."""
    if not verdict.startswith(("lower", "higher")):
        return None
    steps = holm(tests)
    sign = -1.0 if verdict.startswith("lower") else 1.0
    if all(steps[name]["rejected"] and np.sign(c["mean"]) == sign for name, c in tests.items()):
        return "due to the entropy space, including its range"
    if all(c["inside_margin"] for c in tests.values()):
        return "equivalent in the entropy space, including its range"
    return "the entropy space, including its range, and the temperature level not separated"


def _difference_line(c: dict) -> str:
    return (f"mean d {c['mean']:+.4f}, 95% interval [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}], 90% interval [{c['ci90'][0]:+.4f}, {c['ci90'][1]:+.4f}] "
            f"over {c['n']} seeds, IQM {c['iqm']:+.4f}, P(an OC-SAC run fails less than a SAC run) {c['probability_oc_sac_fails_less']:.3f}, "
            f"OC-SAC lower on {c['seeds_oc_sac_lower']} of {c['n']} seeds")  # fmt: skip


def _agent_line(variant: str, sigma: str, r: dict) -> str:
    over = f" over {r['episodes']} evaluation episodes, one deterministic policy" if "episodes" in r else f" over {r['runs']} seeds"
    line = f"  {variant} at noise {float(sigma):g}: mean {r['mean']:.4f}, 95% interval [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]{over}, IQM {r['iqm']:.4f}; "
    if r["learned"] is None:
        line += "share of the replanner's gain and runs learned not computed: the replanner does not fail less than uniform mixing here; "
    else:
        line += (f"share of the replanner's gain {r['share_of_replanner_gain']:.3f}, 95% interval [{r['share_ci95'][0]:.3f}, {r['share_ci95'][1]:.3f}]; "
                 f"learned {r['learned']} of {r['runs']} (95% interval [{r['learned_ci95'][0]:.3f}, {r['learned_ci95'][1]:.3f}]), ")  # fmt: skip
    return line + f"diverged {r['diverged']}"


def score(selection: dict, reports: list[dict], digests: dict[str, str], own: str, prereg_text: str, prereg_sha256: str) -> tuple[list[str], dict]:
    check_prereg(prereg_text, own, selection)
    found = check_reports(reports, selection)
    if found["primary"]["prereg_sha256"] != prereg_sha256:
        raise ValueError(f"the primary arm's report {_name(found['primary'])} ran under another preregistration than the one given")
    arms = {arm["arm"]: arm for arm in selection["arms"]}
    primary = found["primary"]
    coarse = selection["resolution"]["coarser_than_m"]
    lines = [f"scorer experiments/score_line_b.py sha256 {own}",
             f"line B test score, L* = {selection['length']}, m = {MARGIN:g}, {len(found)} launched arm(s); d = OC-SAC minus SAC in the stochastic "
             f"policy's expected failure rate, lower means OC-SAC fails less"]  # fmt: skip
    tail = [f"input {name} sha256 {digest}" for name, digest in sorted(digests.items())]
    floor = floor_check(primary)
    lines.append(floor_line(floor, "test"))
    result = {"scorer_sha256": own, "inputs": digests, "margin": MARGIN, "floor": floor, "rider": coarse}
    if not floor["passes"]:
        lines.append("line B is not tested: U - R at noise 0 is below 2m; no difference is computed")
        lines.append(f"verdict sentence: {sentence('not tested', coarse)}")
        return lines + tail, result | {"verdict": "not tested", "sentence": sentence("not tested", coarse)}

    seeds = sorted(arms["primary"]["seeds"])
    agents = {variant: {str(s): agent_row(primary, variant, s, seeds) for s in SIGMAS} for variant in VARIANTS}
    references = {label: {str(s): reference_row(primary, prefix, s) for s in SIGMAS} for label, prefix in REFERENCES.items()}
    tuned = contrast(primary, 0.0, seeds)
    tuned["sign_flip"] = sign_flip(tuned["d"])
    verdict = tuned_verdict(tuned)
    both, allowed = both_diverged(primary, 0.0, seeds), allowance(len(seeds))
    refused = None
    if verdict.startswith(("lower", "higher")) and tuned["sign_flip"]["p"] > LEVEL:
        side = "below" if verdict.startswith("lower") else "above"
        verdict, refused = "inconclusive", (f"{verdict} refused: the 95% t-interval lies {side} 0 but the paired sign-flip test does not reject at "
                                            f"{LEVEL:g} (p = {tuned['sign_flip']['p']:.4g}, {tuned['sign_flip']['method']})")  # fmt: skip
    elif verdict == "equivalent" and (selection.get("bias_bound") or {}).get("passes") is not True:
        verdict, refused = "not tested", "equivalent refused: the val selection's bias bound did not pass (max_i B_i >= m)"
    elif verdict == "equivalent" and both > allowed:
        verdict, refused = "inconclusive", f"equivalent refused: both agents diverged on {both} test seeds, more than a(n) = {allowed}"
    near = tuned["inside_margin"] and all(agents[v]["0.0"]["share_ci95"][0] >= NEAR_REFERENCE for v in VARIANTS)
    flags = (["both near the reference"] if near else []) + arms["primary"]["flags"] + ([refused] if refused else [])
    lines.append(f"m = {MARGIN:g} is {MARGIN / floor['uniform_minus_replanner']:.3f} of U - R at noise 0")
    lines.append("each agent at its val selection (" + ", ".join(f"{v}: {selection['chosen'][v]}" for v in VARIANTS) + "), own statistics, "
                 "beside the tuned-cycling and myopic-greedy references on the same episodes:")  # fmt: skip
    for sigma in map(str, SIGMAS):
        lines += [_agent_line(variant, sigma, agents[variant][sigma]) for variant in VARIANTS]
        lines += [_agent_line(f"reference {label} ({r[sigma]['name']})", sigma, r[sigma]) for label, r in references.items()]
    lines.append(f"both agents diverged on {both} of {len(seeds)} primary test seeds at noise 0, a(n) = max(1, floor(n / 10)) = {allowed}: "
                 f"an equivalence needs at most a(n), since the pooled-worst imputation sets d = 0 on such a seed")  # fmt: skip
    lines.append(f"primary (noise 0, two-sided 95% t-interval, equivalence margin m): {_difference_line(tuned)}; paired sign-flip test "
                 f"p = {tuned['sign_flip']['p']:.4g} ({tuned['sign_flip']['method']}) -> {verdict}" + "".join(f"; {flag}" for flag in flags))  # fmt: skip
    lines.append(f"verdict sentence: {sentence(verdict, coarse)}")
    secondary = contrast(primary, 0.2, seeds)
    lines.append(f"secondary (noise 0.2, against the every-quarter replanner; L* is qualified at noise 0 only, so no verdict): {_difference_line(secondary)}")

    tests = {name: contrast(found[name], 0.0, sorted(arms[name]["seeds"])) for name in ("matched-oc-sac", "matched-sac") if name in found}
    steps = holm(tests)
    for name in ("matched-oc-sac", "matched-sac"):
        arm, whose = arms[name], name[len("matched-"):]
        if name not in tests:
            lines.append(f"matched arm {name} (both agents at {whose}'s selection): not launched, {arm['reason']}")
            continue
        c, step = tests[name], steps[name]
        lines.append(f"matched arm {name} (both agents at {whose}'s selection, {' '.join(arm['settings'])}): {_difference_line(c)}; "
                     f"paired t-test p = {c['p']:.4g}, Holm threshold {step['threshold']:g} -> {'rejected' if step['rejected'] else 'not rejected'}"
                     + "".join(f"; {flag}" for flag in arm["flags"]))  # fmt: skip
    reading = matched_reading(tests, verdict) if tests else None
    if not tests:
        lines.append("attribution: no matched arm ran; both agents selected the same configuration, so the tuned contrast is itself made at "
                     "one configuration for both agents")  # fmt: skip
    elif reading is None:
        lines.append(f"attribution: not read, since the tuned verdict is {verdict!r}, not lower or higher; the matched arms above are descriptive")
    else:
        carried = [flag for name in tests for flag in arms[name]["flags"]]
        lines.append(f"attribution (Holm at {LEVEL:g} across {len(tests)} matched arm(s)" + (", the other not launched" if len(tests) == 1 else "")
                     + f"): {reading}" + "".join(f"; {flag}" for flag in carried))  # fmt: skip
    lines.append(TREATMENT_COST)
    result |= {"verdict": verdict, "sentence": sentence(verdict, coarse), "flags": flags, "both_diverged": both, "allowance": allowed,
               "primary": tuned, "secondary": secondary, "agents": agents, "references": references,
               "matched": {"arms": {name: c | steps[name] for name, c in tests.items()}, "reading": reading}}  # fmt: skip
    return lines + tail, result


def main() -> int:
    parser = _Parser(description="Line B's test score from the val selection printout and every launched arm's test report.")
    parser.add_argument("reports", type=Path, nargs="+", help="one test report per launched arm")
    parser.add_argument("--selection", type=Path, required=True, help="the printout of experiments/val_selection.py, whose last line is its result")
    parser.add_argument("--prereg", type=Path, required=True, help="the primary arm's preregistration, with its score_line_b_sha256: and val_commit: lines")
    args = parser.parse_args()
    own = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    try:
        digests = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in [args.selection, args.prereg, *args.reports]}
        selection = selection_result(args.selection.read_text(encoding="utf-8"))
        reports = []
        for path in args.reports:
            report = json.loads(path.read_text(encoding="utf-8"))
            report["_path"] = str(path)
            reports.append(report)
        prereg = args.prereg.read_bytes()
        lines, result = score(selection, reports, digests, own, prereg.decode("utf-8"), hashlib.sha256(prereg).hexdigest())
    except (KeyError, ValueError, OSError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
    print("\n".join(lines))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
