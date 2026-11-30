"""Line B's val selection: each agent's configuration, the matched-temperature curve, the bias bound, the test sizing and the test launches.

    python experiments/val_selection.py --step1 <step-1 printout> --step2 <step-2 printout> --probe <step-1 probe report> \
        --out runs/val_selection runs/train/<val report>.json ...

The rules are those of arena/2026-11-28-line-b-prereg-open-fields-outcome.md ("Adopted composite",
D1-D4 and D7) with the decisions of decisions/2026-11-29.md ("Adversarial review of the line-B
design, before val"), m = 0.01 the equivalence margin in expected failure rate. The inputs are the
step-1 and step-2 checkers' printouts, whose last lines are their results as JSON, the step-1
probe report of the cluster (the f0 report at 24 000 decisions step 1 was checked with), and one
val report per configuration of step-1 design 2026-11-30 (experiments/step1_designs.json), as
tools/launch_val_selection.sh launches them. Every check runs before any value is computed, and
any failure refuses with exit 1 and writes nothing:
  - no printout for this L* exists in --out: one selection per L*, never a second;
  - step 1 is CONVERGED for design 2026-11-30, and both agents of every report trained for its L*;
  - the reports are exactly the design's configurations, one each, at class sizes
    (8, 5, 4, 2, 1) and noise 0 and 0.2 (decisions/2026-11-26.md, "Toy claim design, fixed
    before any val data"), on the first 10 val seeds of seeds.yaml (CLAUDE.md, Protocol),
    with the default delay and lam, every (agent, noise, seed) run present once;
  - the two agents of a report differ in their entropy space and nothing else, and each
    agent's settings are equal across reports but for the configuration's own (temperature,
    alpha, target fraction, critic entropy, and the drug embedding its condition sets);
  - one clean commit, one set of evaluation episodes, equal baselines (to 1e-12), no pairing
    defect, one platform label, and every job and launch on one platform fingerprint with the
    full canary: the fingerprint a test launch must match (train_agent.check_test_fingerprint);
  - every completed c-given run of an agent records the same reachable entropy range, the bias
    bound's input;
  - this checkout is that commit with clean code (train_agent.git_state), so the script that
    selects is the committed one;
  - step 2 passed, asks to widen the fixed grid neither upward nor downward, and checked the
    19 configurations of the design at L* on (8, 5, 4, 2, 1), once each and nothing else;
  - the val fingerprint equals the step-1 probe's job fingerprint: the test must match val's
    fingerprint, and L* was qualified on step 1's.

Floor (D4), before any agent value: at noise 0, uniform mixing minus the every-quarter
replanner, U - R, from the val baselines alone, must be at least 2m = 0.02. Below it, a
replanner that fails no less than uniform mixing included, line B is "not tested": no agent
row is printed, no test seed is spent, and the script prints the floor line and its result and
exits 1. Beside it, from the baselines alone: 0.05 (U - R) / m, step 1's convergence margin on
g (0.05 of the replanner's gain) in units of m; above 1, every verdict sentence of the scorer
carries the rider "at L*, whose convergence is resolved to 0.05 of the replanner's gain, coarser
than m". Where the replanner does not fail less than uniform mixing at noise
0.2, runs learned there are printed as not computed; nothing is refused for it.

Then, for each agent and configuration, over its 10 val seeds at each noise level:
  - the primary metric is the stochastic policy's expected failure rate, the mean over the
    report's evaluation episodes (decisions/2026-11-26.md); lower is better;
  - every run is counted: in an agent's own row a diverged run takes max(uniform, the agent's
    own worst completed run of that report and noise level) (decisions/2026-11-26.md, "Code
    standards pass", revised imputation), the step-1 checker's g = min(0, the lowest g);
  - reported: the mean over the 10 seeds with its two-sided 95% t-interval, the interquartile
    mean, the runs that learned (more than half the every-quarter replanner's gain over
    uniform on the report's own episodes at that noise level; a diverged run has not learned)
    and the runs that diverged; noise 0 is the selection statistic, noise 0.2 a descriptive row.
Selection (D2, D3; decisions/2026-11-29.md; CLAUDE.md, Protocol): each agent takes the c-given
candidate with the lowest mean at noise 0 over the 10 val seeds, every run counted, among all 17
of decisions/2026-11-28.md ("Val consequences"), the critic construction chosen like the
temperature. An exact tie goes to the configuration earlier in the design table (fixed
ascending, then learned ascending, the coupled critic before the decoupled;
arena/2026-11-23-temperature-outcome.md). A configuration step 1 flagged as not qualified stays a
candidate of both agents and is flagged wherever it is reported. The two no-c configurations
are printed as descriptive within-agent rows: never selectable, never run at test.

Selection bias, beside each agent's selection, descriptive only (decisions/2026-11-29.md,
"Claim B literature pass"; it changes no selection): the val seeds are resampled with
replacement 2 000 times at seed 0, one draw shared by the 17 candidates since they train on the
same seeds; in each resample the candidate with the lowest resampled noise-0 mean is taken, and
its resampled mean minus its own full-sample mean is recorded. Printed: the mean of those
differences, with their 95% percentile interval. A negative value estimates how far taking the
best of 17 pulls the chosen mean below that configuration's own mean.

Matched-temperature curve (D1), one per critic construction, fixed 0 in both (it has no
entropy bonus to place): for each c-given candidate and noise level, the per-seed paired
difference OC-SAC minus SAC, a diverged run taking the pooled worst of the paired comparison
(max(uniform, the worst completed run of either agent), decisions/2026-11-26.md), with its
two-sided 95% t-interval over the 10 seeds and its interquartile mean, labelled "selection
seeds, descriptive".

Matched arms (D1; arena/2026-11-24-design-outcome.md, section 1): each agent's matched alpha
is its selection's fixed alpha, or for a learned selection the median over the selection's
completed runs of the last training window's temperature. The companion arm of an agent's
selection trains both agents at that whole configuration (temperature and critic
construction), a learned temperature replaced by the matched alpha. It is not launched when
its matched alpha is 0, where the two agents are identical; no companion runs when both
agents select the same configuration. A learned selection with no completed run gives no
matched alpha and stops for the owner.

Bias bound (the not-tested rule of arena/2026-11-24-design-outcome.md, section 1, applied
unchanged to coupled and decoupled selections, decisions/2026-11-29.md): for each agent at its
selection, B_i = alpha_i (H_max,i - H_floor,i) / reward_scale in expected-failure-rate units,
alpha_i its matched alpha, H_floor,i and H_max,i the reachable entropy range its completed
c-given runs record (one range per agent: it depends on the entropy space and the embedding
only), reward_scale its SACConfig's. If max_i B_i < m, the test arms are "not tested": no test
launch is proposed, no test seed is spent, and the script exits 1. If min_i B_i < m <= max_i B_i,
the primary arm carries "entropy against effectively none", and the entropy-space reading comes
from the matched arms alone. The realised share alpha_i (mean evaluation entropy at noise 0 -
H_floor,i) / reward_scale is printed beside it, descriptive.

Sizing (D7), from the noise-0 per-seed values of the two selected rows, a diverged run taking
the pooled worst over both rows: sigma_d is the larger of the paired differences' SD and
sqrt(s_OC^2 + s_SAC^2), inflated to its 80% upper confidence limit by sqrt(9 / chi2_0.20,9);
n is the smallest n >= 10 with n >= ((t_0.95,n-1 + t_0.90,n-1) sigma_d / m)^2 (two one-sided
tests at 5%, 80% power at a true difference of 0), capped so the 2n pair jobs and 2 baseline
jobs of one launch fit one node's 128 cores, with the planned power printed when capped. The
primary launch trains on test seeds 1000 to 1000 + n - 1, the companion at OC-SAC's
selection on the next n seeds and the companion at SAC's on the n after, every arm at noise
0 and 0.2 with 10 evaluation episodes.

The printout ends with the `platform:`, `platform_fingerprint:`, `val_commit:` and
`score_line_b_sha256:` lines a test preregistration carries, the SHA-256 of this script and of
experiments/train_agent.py's blob at the val commit, the SHA-256 of every input, and the result
as one JSON line, which experiments/score_line_b.py reads. It is printed and written, never
overwritten, to --out/selection_<L*>.txt, for a "not tested" result or a stop for the owner as
well. A chosen mean is the lowest of its candidates on these seeds, biased low by the choice
itself, and is not evidence for any claim.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from check_dev_protocol import (ARITHMETIC_IGNORED, DELTA, _arithmetic_fields, _cell_key, _cell_label, _own_entropy, _report_cell_key, load_design,  # fmt: skip
                                probe_fingerprints)
from stats import _incomplete_beta, t_interval, t_quantile
from train_agent import (CONDITIONS, MIN_TEST_SEEDS, PER_AGENT_FIELDS, REPLANNER, REPORT_SCHEMA, ROOT, VARIANTS, git_state, iqm, load_tiers,
                         pairing_defects)  # fmt: skip

DESIGN = "2026-11-30"
# "2026-11-30b" trains the same cells and differs only in its platform rule (decisions/2026-11-29.md); a step-1 verdict
# under either qualifies L* for the configurations of DESIGN, and step1_result checks that their cells agree
STEP1_DESIGNS = ("2026-11-30", "2026-11-30b")
INSTANCE = (8, 5, 4, 2, 1)
SIGMAS = (0.0, 0.2)
VAL_SEEDS = 10  # the first seeds of the val tier
BASELINE_TOLERANCE = 1e-12
CONFIGURATION_KEYS = ("temperature", "alpha", "target_fraction", "critic_entropy", "drug_embedding")  # what one candidate sets
SELECTABLE = "c-given"  # the condition of the CLAUDE.md candidate set and of the test (D2)
MARGIN = 0.01  # m, the equivalence margin in expected failure rate (arena/2026-11-24-design-outcome.md, section 2)
FLOOR = 2 * MARGIN  # the least U - R at noise 0 for line B to be tested (D4)
SD_UPPER_LIMIT = 0.20  # each val SD is inflated to its 80% upper confidence limit: s sqrt(df / chi2_0.20,df) (D7)
NODE_CORES = 128  # one node of the pinned feature holds one test launch: 2n pair jobs and 2 baseline jobs
TEST_EPISODES = 10  # per policy, as at val, so the sizing spread applies to the test (D7)
ARMS = ("primary", "matched-oc-sac", "matched-sac")  # in seed-block order
RANGE_TOLERANCE = 1e-9  # the reachable entropy range is computed alike for every run of an agent, so its records agree
SELECTION_BIAS_RESAMPLES = 2_000  # bootstrap resamples of the val seeds for the selection-bias estimate, descriptive
SELECTION_BIAS_SEED = 0
RIDER = f"at L*, whose convergence is resolved to {DELTA:g} of the replanner's gain, coarser than m"  # decisions/2026-11-29.md
SCORER = Path(__file__).resolve().parent / "score_line_b.py"
TRAINER = "experiments/train_agent.py"


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        sys.exit(1)


def _name(report: dict) -> str:
    return Path(report["_path"]).name


def t_cdf(x: float, df: int) -> float:
    """P(T <= x) for Student's t with df degrees of freedom, through the regularised incomplete beta stats.t_quantile inverts."""
    tail = 0.5 * _incomplete_beta(df / (df + x * x), df / 2.0, 0.5)
    return 1.0 - tail if x >= 0 else tail


def _lower_gamma(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x): its series below a + 1, one minus Lentz's continued fraction for Q above."""
    if x <= 0.0:
        return 0.0
    front = math.exp(-x + a * math.log(x) - math.lgamma(a))
    if x < a + 1.0:
        term = total = 1.0 / a
        for k in range(1, 1000):
            term *= x / (a + k)
            total += term
            if abs(term) < 1e-16 * abs(total):
                break
        return front * total
    tiny = 1e-300
    b, c, d = x + 1.0 - a, 1.0 / tiny, 1.0 / (x + 1.0 - a)
    h = d
    for k in range(1, 1000):
        numerator = -k * (k - a)
        b += 2.0
        d = numerator * d + b
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = b + numerator / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        if abs(d * c - 1.0) < 1e-16:
            break
    return 1.0 - front * h


def chi2_quantile(probability: float, df: int) -> float:
    """The `probability` quantile of the chi-square distribution with df degrees of freedom, by bisection on its CDF."""
    if not 0.0 < probability < 1.0 or df < 1:
        raise ValueError(f"need 0 < probability < 1 and df >= 1, got probability {probability} and df {df}")
    lo, hi = 0.0, float(df)
    while _lower_gamma(df / 2.0, hi / 2.0) < probability:
        hi *= 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if _lower_gamma(df / 2.0, mid / 2.0) < probability else (lo, mid)
    return (lo + hi) / 2.0


def checker_result(text: str) -> dict:
    """A checker printout's result: its last non-empty line, as JSON; only that line is read."""
    lines = [line for line in text.splitlines() if line.strip()]
    return json.loads(lines[-1]) if lines else {}


def step1_result(text: str) -> dict:
    """The step-1 checker's verdict from its printout's last line; refused unless a design of STEP1_DESIGNS CONVERGED at a length."""
    result = checker_result(text)
    if result.get("design") not in STEP1_DESIGNS or result.get("verdict") != "CONVERGED" or not isinstance(result.get("length"), int):
        raise ValueError(f"step 1 must be CONVERGED for a design of {STEP1_DESIGNS} with an L*; its printout ends with "
                         f"verdict {result.get('verdict')!r} for design {result.get('design')!r}")  # fmt: skip
    if load_design(result["design"])["cells"] != load_design(DESIGN)["cells"]:
        raise ValueError(f"design {result['design']} does not train the cells of design {DESIGN}")
    return result


def check_step2(result: dict, length: int, design: dict) -> None:
    """Refuse unless step 2 passed, asks to widen the fixed grid neither way, and checked the design's configurations at L* on its instance, once each and nothing else."""
    if result.get("failed") is not False:
        raise ValueError("step 2 did not pass")
    for direction in ("upward", "downward"):
        if result.get(f"widen_{direction}") is not False:
            raise ValueError(f"step 2 asks to widen the fixed grid {direction}, which the owner applies before val")
    checked = result.get("reports")
    if not isinstance(checked, list):
        raise ValueError("the step-2 result lists no reports, so it cannot be tied to L*")
    off = [r.get("name") for r in checked if r.get("length") != length or tuple(r.get("instance") or ()) != INSTANCE]
    if off:
        raise ValueError(f"step 2 checked reports off L* = {length} or off class sizes {list(INSTANCE)}: {off}")
    wanted = sorted(_cell_label(_cell_key(cell)) for cell in design["cells"])
    if sorted(r.get("configuration") for r in checked) != wanted:
        raise ValueError(f"step 2 must check the {len(wanted)} configurations of design {DESIGN} at L* once each and nothing else, "
                         f"got {sorted(str(r.get('configuration')) for r in checked)}")  # fmt: skip


def check_probe(probe: dict, fingerprint: str) -> None:
    """Refuse unless the step-1 probe's jobs carry the one fingerprint every val job carried."""
    found = set().union(*probe_fingerprints([probe]).values())
    if found != {fingerprint}:
        raise ValueError(f"the step-1 probe {_name(probe)} carries job fingerprint(s) {sorted(found)}, not val's {fingerprint}: "
                         f"the test must match val's fingerprint and L* was qualified on the probe's")  # fmt: skip


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_state(commit: str) -> dict:
    """This checkout's commit and whether its code is clean (train_agent.git_state), this script's and the scorer's SHA-256, and that of train_agent.py's blob at `commit`."""
    git = git_state()
    blob = subprocess.run(["git", "cat-file", "blob", f"{commit}:{TRAINER}"], cwd=ROOT, capture_output=True)
    return {"commit": git["commit"], "dirty": git["dirty"], "val_selection_sha256": sha256_file(Path(__file__).resolve()),
            "score_line_b_sha256": sha256_file(SCORER), "train_agent_sha256": hashlib.sha256(blob.stdout).hexdigest() if blob.returncode == 0 else None}  # fmt: skip


def same_training_code(commit: str, head: str, root: Path = ROOT) -> bool:
    """Whether `head` descends from `commit` and the training code (train_agent.VAL_CODE_PATHS) is the same at both."""
    from train_agent import VAL_CODE_PATHS

    if subprocess.run(["git", "merge-base", "--is-ancestor", commit, head], cwd=root, capture_output=True).returncode != 0:
        return False
    return subprocess.run(["git", "diff", "--quiet", commit, head, "--", *VAL_CODE_PATHS], cwd=root, capture_output=True).returncode == 0


def check_code(code: dict, commit: str) -> None:
    """Refuse unless the selecting script is committed and clean, at the val reports' commit or a later one with the same training code.

    A later commit is allowed so that a selection rule fixed before any val outcome is read (decisions/2026-11-29.md,
    option A) can be committed and run; the training code a test must equal is still the val commit's.
    """
    if code["dirty"] is not False:
        raise ValueError(f"the val selection runs only from the val reports' commit {commit}, or a later commit with the same training code, "
                         f"with clean code; this checkout {code['commit']} has uncommitted code")  # fmt: skip
    if code["commit"] != commit and not same_training_code(commit, code["commit"]):
        raise ValueError(f"the val selection runs only from the val reports' commit {commit} or a later commit with the same training code; "
                         f"{code['commit']} is neither")  # fmt: skip
    if code["train_agent_sha256"] is None:
        raise ValueError(f"{TRAINER} has no blob at {commit}")


def printout_path(out: Path, length: int) -> Path:
    """Where the printout for L* goes; refused if any printout for that L* exists, since a second is never written."""
    earlier = sorted({*out.glob(f"selection_{length}.txt"), *out.glob(f"selection_{length}_*.txt")})
    if earlier:
        raise ValueError(f"a val selection printout for L* = {length} exists ({earlier[0].name}); a second is never written")
    return out / f"selection_{length}.txt"


def val_seeds(seeds_file: Path = ROOT / "seeds.yaml") -> list[int]:
    return list(load_tiers(seeds_file)["val"][:VAL_SEEDS])


def platform_check(reports: list[dict], platform_rule: str = "probe-set") -> list[str]:
    """Refuse unless the val launches and jobs are one platform under step 1's platform rule; the lines naming admitted jobs.

    Every launch must carry one fingerprint F. Under "probe-set" every job carries F too. Under
    "probe-set-arithmetic" (step-1 design 2026-11-30b) a job may instead differ from a job carrying F
    only in ARITHMETIC_IGNORED, its other recorded fields, the full canary included, identical and
    reproducing its own fingerprint: the shared file system's transient metadata faults change
    distributions_sha256 without changing arithmetic (decisions/2026-11-29.md).
    """
    launches = {r["platform_fingerprint"] for r in reports}
    if len(launches) != 1:
        raise ValueError(f"the launches carry {len(launches)} platform fingerprints, not one, so no test launch can match them")
    (launch,) = launches
    runs = [(r, run) for r in reports for run in r["runs"]]
    if any(run["host"]["fingerprint"]["arithmetic_canary"]["size"] != "full" for _, run in runs):
        raise ValueError("a job ran with a reduced arithmetic canary or off its launch's fingerprint")
    off = [(r, run) for r, run in runs if run["host"]["fingerprint"]["platform_fingerprint"] != launch or not run["fingerprint_matches_launch"]]
    if not off:
        return []
    if platform_rule != "probe-set-arithmetic":
        raise ValueError(f"the launches and jobs carry {1 + len({run['host']['fingerprint']['platform_fingerprint'] for _, run in off} - {launch})} "
                         f"platform fingerprints, not one, so no test launch can match them")  # fmt: skip
    reference = [run["host"]["fingerprint"] for _, run in runs if run["host"]["fingerprint"]["platform_fingerprint"] == launch]
    fields = _arithmetic_fields(reference[0]) if reference else None
    if fields is None:
        raise ValueError("no job reproduces the launch fingerprint from its recorded fields, so probe-set-arithmetic cannot be applied")
    for r, run in off:
        if run["host"]["fingerprint"]["platform_fingerprint"] == launch or _arithmetic_fields(run["host"]["fingerprint"]) != fields:
            raise ValueError(f"{_name(r)}: {run['variant']} seed {run['seed']} at noise {run['sigma']:g} ran off the launch's fingerprint in a field "
                             f"other than {' and '.join(ARITHMETIC_IGNORED)}, so it is not val's platform")  # fmt: skip
    return [f"note probe-set-arithmetic: {_name(r)} {run['variant']} seed {run['seed']} at noise {run['sigma']:g} ran on fingerprint "
            f"{run['host']['fingerprint']['platform_fingerprint']}, which differs from the launch's {launch} only in {' and '.join(ARITHMETIC_IGNORED)}; "
            f"counted as val's platform" for r, run in off]  # fmt: skip


def check_reports(reports: list[dict], design: dict, length: int, seeds: list[int], platform_rule: str = "probe-set") -> dict[tuple, dict]:
    """Configuration key -> its one report, after every check that reads no outcome."""
    wanted = [_cell_key(cell) for cell in design["cells"]]
    by_key: dict[tuple, dict] = {}
    for report in reports:
        name, args, cfg = _name(report), report["args"], report["sac_config"]
        if report.get("report_schema") != REPORT_SCHEMA:
            raise ValueError(f"{name} has report schema {report.get('report_schema')}, not {REPORT_SCHEMA}")
        if args["tier"] != "val":
            raise ValueError(f"{name} is a {args['tier']}-tier launch, not val")
        if tuple(report["class_structure"]["class_sizes"]) != INSTANCE or tuple(args["sigmas"]) != SIGMAS:
            raise ValueError(f"{name} must train at class sizes {list(INSTANCE)} and noise {list(SIGMAS)}")
        if args["seeds"] != seeds:
            raise ValueError(f"{name} must train on the val seeds {seeds}, got {args['seeds']}")
        if args["delay"] is not None or args["lam"] is not None:
            raise ValueError(f"{name} must use the default delay and lam")
        if report["git"]["dirty"] is not False:
            raise ValueError(f"{name} ran from uncommitted code")
        defects = sorted(set(report["pairing_defects"]) | set(pairing_defects(report["runs"])))
        if defects:
            raise ValueError(f"{name} has pairing defects: {defects}")
        if any(cfg[variant]["entropy"] != VARIANTS[variant]["entropy"] for variant in VARIANTS):
            raise ValueError(f"{name}: an agent trained in another entropy space than its own")
        if len({json.dumps({k: v for k, v in cfg[variant].items() if k != "entropy"}, sort_keys=True) for variant in VARIANTS}) != 1:
            raise ValueError(f"{name}: the two agents differ beyond their entropy space")
        if cfg["oc-sac"]["drug_embedding"] != CONDITIONS.get(report["condition"]):
            raise ValueError(f"{name}: the drug embedding is not the one condition {report['condition']!r} sets")
        if cfg["oc-sac"]["total_quarters"] != length:
            raise ValueError(f"{name} trained for {cfg['oc-sac']['total_quarters']} decisions, not step 1's L* of {length}")
        key = _report_cell_key(report)
        if key not in wanted:
            raise ValueError(f"{name} is a {_cell_label(key)} launch, which design {DESIGN} does not include")
        if key in by_key:
            raise ValueError(f"two reports for {_cell_label(key)}: {_name(by_key[key])} and {name}")
        by_key[key] = report
        expected = sorted((variant, sigma, seed) for variant in VARIANTS for sigma in SIGMAS for seed in seeds)
        if sorted((run["variant"], run["sigma"], run["seed"]) for run in report["runs"]) != expected:
            raise ValueError(f"{name} must hold exactly one run per agent, noise level and val seed")
    missing = [_cell_label(key) for key in wanted if key not in by_key]
    if missing:
        raise ValueError(f"no report for {', '.join(missing)}: every configuration of design {DESIGN} is a candidate of both agents")

    def shared(report: dict, variant: str) -> str:
        return json.dumps({k: v for k, v in report["sac_config"][variant].items() if k not in CONFIGURATION_KEYS}, sort_keys=True)

    first = reports[0]
    for report in reports[1:]:
        if any(shared(report, variant) != shared(first, variant) for variant in VARIANTS):
            raise ValueError(f"{_name(report)} and {_name(first)} differ in shared agent settings beyond the configuration")
        for sigma in SIGMAS:
            for baseline in ("uniform", REPLANNER):
                a = np.asarray(first["baselines"][str(sigma)][baseline]["expected_failure_rate"])
                b = np.asarray(report["baselines"][str(sigma)][baseline]["expected_failure_rate"])
                if a.shape != b.shape or np.max(np.abs(a - b)) > BASELINE_TOLERANCE:
                    raise ValueError(f"baselines {baseline} at noise {sigma} differ between {_name(first)} and {_name(report)}")
    for what, value in (("commit or code state", lambda r: (r["git"]["commit"], r["git"]["code_diff_sha256"])),
                        ("evaluation episodes", lambda r: (tuple(r["evaluation_episode_seeds"]), r["args"]["episodes"])),
                        ("platform label", lambda r: r.get("platform"))):  # fmt: skip
        if len({value(r) for r in reports}) != 1:
            raise ValueError(f"the reports differ in {what}")
    platform_check(reports, platform_rule)
    for variant in VARIANTS:
        entropy_range(reports, variant)  # the bias bound's input, checked before any value
    return by_key


def floor_check(report: dict) -> dict:
    """U - R at noise 0 from the report's baselines alone, against the floor 2m (D4)."""
    base = report["baselines"]["0.0"]
    gap = float(np.mean(base["uniform"]["expected_failure_rate"]) - np.mean(base[REPLANNER]["expected_failure_rate"]))
    return {"noise": 0.0, "uniform_minus_replanner": gap, "floor": FLOOR, "passes": gap >= FLOOR}


def floor_line(floor: dict, where: str) -> str:
    return (f"floor: at noise 0, uniform minus the every-quarter replanner on the {where} baselines U - R = {floor['uniform_minus_replanner']:.4f}, "
            f"floor 2m = {floor['floor']:g} -> {'PASS' if floor['passes'] else 'NOT TESTED'}")  # fmt: skip


def resolution(floor: dict) -> dict:
    """Step 1's convergence margin on g, DELTA of the replanner's gain over uniform at noise 0, in failure rate and in units of m, from baselines only."""
    width = DELTA * floor["uniform_minus_replanner"]
    return {"delta": DELTA, "failure_rate": width, "in_units_of_m": width / MARGIN, "coarser_than_m": width / MARGIN > 1.0}


def has_scale(report: dict, sigma: float) -> bool:
    """Whether the replanner fails less than uniform mixing at this noise level, so a run's share of its gain, and learned, are defined."""
    base = report["baselines"][str(sigma)]
    return float(np.mean(base["uniform"]["expected_failure_rate"])) > float(np.mean(base[REPLANNER]["expected_failure_rate"]))


def _cell(report: dict, variant: str, sigma: float) -> tuple[dict[int, float], dict[int, bool], int]:
    """Per seed, one agent's primary metric at one noise level (a diverged run imputed) and whether it learned; and the diverged count."""
    base = report["baselines"][str(sigma)]
    uniform, replanner = float(np.mean(base["uniform"]["expected_failure_rate"])), float(np.mean(base[REPLANNER]["expected_failure_rate"]))
    runs = {run["seed"]: run for run in report["runs"] if run["variant"] == variant and run["sigma"] == sigma}
    done = {seed: float(np.mean(run["expected_failure_rate"])) for seed, run in runs.items() if "diverged" not in run}
    imputed = max([uniform, *done.values()])
    values = {seed: done.get(seed, imputed) for seed in sorted(runs)}
    learned = {seed: seed in done and uniform > replanner and (uniform - done[seed]) / (uniform - replanner) > 0.5 for seed in sorted(runs)}
    return values, learned, len(runs) - len(done)


def paired_values(oc_report: dict, sac_report: dict, sigma: float, seeds: list[int]) -> tuple[list[float], list[float]]:
    """Per seed, OC-SAC's value from oc_report and SAC's from sac_report at one noise level, for a paired comparison.

    A diverged run takes the pooled worst: max(uniform, the worst completed run of either
    agent of the two rows at that noise level), so a seed where both diverged gives a
    difference of 0. The two reports share their baselines.
    """
    rows = {"oc-sac": oc_report, "sac": sac_report}
    done = {variant: {run["seed"]: float(np.mean(run["expected_failure_rate"])) for run in rows[variant]["runs"]
                      if run["variant"] == variant and run["sigma"] == sigma and "diverged" not in run} for variant in VARIANTS}  # fmt: skip
    uniform = float(np.mean(oc_report["baselines"][str(sigma)]["uniform"]["expected_failure_rate"]))
    worst = max([uniform, *done["oc-sac"].values(), *done["sac"].values()])
    oc, sac = ([done[variant].get(seed, worst) for seed in seeds] for variant in VARIANTS)
    return oc, sac


def difference(oc: list[float], sac: list[float]) -> dict:
    """The paired differences OC-SAC minus SAC with their mean's two-sided 95% t-interval and their interquartile mean."""
    d = [a - b for a, b in zip(oc, sac)]
    ci = t_interval(d)
    return {"d": d, "mean": ci["mean"], "ci95": [ci["mean"] - ci["half_width"], ci["mean"] + ci["half_width"]], "iqm": iqm(d)}


def row(report: dict, variant: str, seeds: list[int]) -> dict:
    """One agent's line of the table for one configuration: its noise-0 statistics, which the selection reads, and each noise level's.

    Where the replanner does not fail less than uniform mixing, learned is not computed (None).
    """
    by_noise = {}
    for sigma in SIGMAS:
        values, learned, diverged = _cell(report, variant, sigma)
        rates = [values[seed] for seed in seeds]
        interval = t_interval(rates)
        by_noise[str(sigma)] = {"mean": interval["mean"], "ci95": [interval["mean"] - interval["half_width"], interval["mean"] + interval["half_width"]],
                                "iqm": iqm(rates), "runs": len(rates), "learned": sum(learned.values()) if has_scale(report, sigma) else None,
                                "diverged": diverged}  # fmt: skip
    alphas = [run["alpha_path"][-1] for run in report["runs"] if run["variant"] == variant and "diverged" not in run and run["alpha_path"]]
    return by_noise["0.0"] | {"by_noise": by_noise, "median_last_window_alpha": float(np.median(alphas)) if alphas else None,
                              "completed_runs_with_alpha": len(alphas)}  # fmt: skip


def selection_bias(values: np.ndarray) -> dict:
    """The bootstrap estimate of the selection bias of taking the lowest of the candidates' means, descriptive only.

    values (candidates, seeds): each candidate's per-seed noise-0 values as its row reads them
    (a diverged run imputed), the candidates in design order. Every resample draws the seeds with
    replacement, the same draw for every candidate; the candidate with the lowest resampled mean
    (an exact tie to the earlier, as in the selection) gives its resampled mean minus its own
    full-sample mean. Returned: the mean of those differences and their 2.5th and 97.5th
    percentiles.
    """
    values = np.asarray(values, dtype=float)
    seeds = values.shape[1]
    index = np.random.default_rng(SELECTION_BIAS_SEED).integers(seeds, size=(SELECTION_BIAS_RESAMPLES, seeds))
    means = values[:, index].mean(axis=2)  # (candidates, resamples)
    best = np.argmin(means, axis=0)
    gaps = means[best, np.arange(SELECTION_BIAS_RESAMPLES)] - values.mean(axis=1)[best]
    low, high = np.percentile(gaps, [2.5, 97.5])
    return {"resamples": SELECTION_BIAS_RESAMPLES, "seed": SELECTION_BIAS_SEED, "candidates": len(values), "mean": float(gaps.mean()),
            "ci95": [float(low), float(high)]}  # fmt: skip


def entropy_range(reports: list[dict], variant: str) -> dict:
    """One agent's reachable entropy range from every completed c-given run of the val reports, which must agree (it depends on the entropy space and embedding only)."""
    ranges = [(run["entropy_range"]["floor"], run["entropy_range"]["maximum"]) for report in reports if report["condition"] == SELECTABLE
              for run in report["runs"] if run["variant"] == variant and "diverged" not in run]  # fmt: skip
    if not ranges:
        raise ValueError(f"no completed {SELECTABLE} run of {variant} records its reachable entropy range, which the bias bound needs")
    floor, maximum = ranges[0]
    if any(abs(a - floor) > RANGE_TOLERANCE or abs(b - maximum) > RANGE_TOLERANCE for a, b in ranges):
        raise ValueError(f"the {SELECTABLE} runs of {variant} record different reachable entropy ranges")
    return {"floor": floor, "maximum": maximum}


def bias_bound(reports: list[dict], selected: dict[str, dict], matched: dict[str, float]) -> dict:
    """The not-tested rule's B_i = alpha_i (H_max,i - H_floor,i) / reward_scale per agent at its selection, and the realised share beside it.

    selected maps each agent to its selection's report; matched gives alpha_i. The rule is the
    same for a coupled and a decoupled selection (decisions/2026-11-29.md).
    """
    agents = {}
    for variant in VARIANTS:
        report, alpha = selected[variant], matched[variant]
        span = entropy_range(reports, variant)
        scale = report["sac_config"][variant]["reward_scale"]
        spent = [_own_entropy(run, variant) for run in report["runs"] if run["variant"] == variant and run["sigma"] == 0.0 and "diverged" not in run]
        agents[variant] = {"alpha": alpha, **span, "reward_scale": scale, "bound": alpha * (span["maximum"] - span["floor"]) / scale,
                           "realised_share": alpha * (float(np.mean(spent)) - span["floor"]) / scale if spent else None, "completed_runs_at_noise_0": len(spent)}  # fmt: skip
    largest = max(agent["bound"] for agent in agents.values())
    below = [variant for variant in VARIANTS if agents[variant]["bound"] < MARGIN]
    return {"margin": MARGIN, "agents": agents, "max": largest, "passes": largest >= MARGIN, "effectively_none": below if largest >= MARGIN else []}


def tost_power(n: int, sigma: float) -> float:
    """Planned power of two one-sided tests at 5% on n paired seeds at a true difference of 0, SD sigma, margin m."""
    if sigma == 0.0:
        return 1.0
    return max(0.0, 2.0 * t_cdf(MARGIN * math.sqrt(n) / sigma - t_quantile(0.95, n - 1), n - 1) - 1.0)


def sizing(oc: list[float], sac: list[float]) -> dict:
    """The test's seed count n from the noise-0 per-seed val values of the two selected rows (D7)."""
    d = np.subtract(oc, sac)
    df = len(d) - 1
    s_oc, s_sac, s_d = (float(np.std(x, ddof=1)) for x in (oc, sac, d))
    inflation = math.sqrt(df / chi2_quantile(SD_UPPER_LIMIT, df))
    sigma = inflation * max(s_d, math.hypot(s_oc, s_sac))
    cap = (NODE_CORES - len(SIGMAS)) // len(SIGMAS)
    n = next((n for n in range(MIN_TEST_SEEDS, cap + 1) if n >= ((t_quantile(0.95, n - 1) + t_quantile(0.90, n - 1)) * sigma / MARGIN) ** 2), None)
    capped = n is None
    n = cap if capped else n
    return {"sd_oc_sac": s_oc, "sd_sac": s_sac, "sd_paired": s_d, "rho": float(np.corrcoef(oc, sac)[0, 1]) if s_oc > 0 and s_sac > 0 else None,
            "inflation": inflation, "sigma_d": sigma, "n": n, "cap": cap, "capped": capped, "planned_power": tost_power(n, sigma)}  # fmt: skip


def cell_overrides(key: tuple) -> dict:
    """The settings the val launcher gives one configuration (tools/launch_val_selection.sh, cells), as SACConfig overrides."""
    _, temperature, alpha, fraction, critic = key
    out = {"temperature": "fixed", "alpha": alpha} if temperature == "fixed" else {"temperature": "auto", "target_fraction": fraction}
    return out | ({"critic_entropy": critic} if critic != 1.0 else {})


def configuration(overrides: dict) -> dict:
    """The PER_AGENT_FIELDS an agent trains with under `overrides`, the rest at their SACConfig defaults."""
    from ocmdp.agents.oc_sac import SACConfig

    defaults = asdict(SACConfig())
    return {key: overrides.get(key, defaults[key]) for key in PER_AGENT_FIELDS}


def _number(value) -> str:
    """A value as train_agent.py parses it back exactly: the shortest form that round-trips."""
    if isinstance(value, str):
        return value
    short = f"{value:g}"
    return short if float(short) == value else repr(float(value))


def pairs(overrides: dict) -> list[str]:
    return [f"{key}={_number(overrides[key])}" for key in PER_AGENT_FIELDS if key in overrides]


def _arm(name: str, seeds: list[int], length: int, own: dict[str, dict] | None = None, shared: dict | None = None) -> dict:
    """One test launch: its seeds, each agent's configuration and its train_agent.py arguments (per agent for the primary, one --set for a companion)."""
    if own is not None:
        settings = [token for variant in VARIANTS for token in (f"--set-{variant}", *pairs(own[variant]))]
        configured = {variant: configuration(own[variant]) for variant in VARIANTS}
    else:
        settings = ["--set", *pairs(shared)]
        configured = {variant: configuration(shared) for variant in VARIANTS}
    arguments = ["--tier", "test", "--condition", SELECTABLE, "--class-sizes", *map(str, INSTANCE), "--sigmas", *(f"{s:.1f}" for s in SIGMAS),
                 "--quarters", str(length), "--episodes", str(TEST_EPISODES), *settings, "--seeds", *map(str, seeds)]  # fmt: skip
    return {"arm": name, "launched": True, "seeds": seeds, "configuration": configured, "settings": settings, "arguments": arguments, "flags": []}


def _construction(key: tuple) -> str:
    return "coupled" if key[4] == 1.0 else "decoupled, entropy in the actor only"


def select(reports: list[dict], step1: dict, step2: dict, probe: dict, digests: dict[str, str], code: dict) -> tuple[list[str], dict]:
    design = load_design(DESIGN)
    length, seeds = step1["length"], val_seeds()
    platform_rule = load_design(step1["design"])["platform_rule"]  # the rule of the step-1 design that qualified L*
    by_key = check_reports(reports, design, length, seeds, platform_rule)
    order = [_cell_key(cell) for cell in design["cells"]]
    unqualified = set(step1.get("unqualified", []))
    unknown = unqualified - {_cell_label(key) for key in order}
    if unknown:
        raise ValueError(f"step 1 flags configurations the design does not hold: {sorted(unknown)}")
    first = reports[0]
    commit = first["git"]["commit"]
    check_code(code, commit)
    check_step2(step2, length, design)
    check_probe(probe, first["platform_fingerprint"])
    lines = [f"val selection, design {DESIGN}, L* = {length}, {len(order)} configurations, val seeds {seeds[0]}-{seeds[-1]}, "
             f"noise {' and '.join(f'{s:g}' for s in SIGMAS)}, {first['args']['episodes']} evaluation episodes per policy; "
             f"primary metric: the stochastic policy's expected failure rate, lower is better; m = {MARGIN:g}"]  # fmt: skip
    floor = floor_check(first)
    lines.append(floor_line(floor, "val"))
    pins = {"val_selection_sha256": code["val_selection_sha256"], "score_line_b_sha256": code["score_line_b_sha256"], "train_agent_sha256": code["train_agent_sha256"]}
    result = {"design": DESIGN, "length": length, "seeds": seeds, "sigmas": list(SIGMAS), "episodes": first["args"]["episodes"],
              "platform": first["platform"], "platform_fingerprint": first["platform_fingerprint"], "val_commit": commit, **pins,
              "step2_reports": [r["name"] for r in step2["reports"]], "unqualified": sorted(unqualified), "floor": floor, "inputs": digests}  # fmt: skip
    tail = [f"val_selection_sha256: {pins['val_selection_sha256']}", f"score_line_b_sha256: {pins['score_line_b_sha256']}",
            f"train_agent_sha256: {pins['train_agent_sha256']}", *(f"input {name} sha256 {digest}" for name, digest in sorted(digests.items()))]  # fmt: skip
    if not floor["passes"]:
        why = ("the replanner does not fail less than uniform mixing at noise 0, so there is no learnable range" if floor["uniform_minus_replanner"] <= 0
               else "U - R at noise 0 is below 2m, so the margin is more than half the learnable range")  # fmt: skip
        lines.append(f"line B is not tested: {why}; no agent row is printed and no test seed is spent")
        return lines + tail, result | {"not_tested": True, "failed": True}
    grain = result["resolution"] = resolution(floor)
    lines.append(f"resolution (baselines only): step 1 resolves convergence to {DELTA:g} of the replanner's gain at noise 0, {DELTA:g} (U - R) = "
                 f"{grain['failure_rate']:.4f} in failure rate, {DELTA:g} (U - R) / m = {grain['in_units_of_m']:.3f}"
                 + (f" > 1: coarser than m, so every verdict sentence carries the rider \"{RIDER}\"" if grain["coarser_than_m"] else " <= 1"))  # fmt: skip
    lines.append(f"step 2: passed without widening, on the {len(step2['reports'])} configurations at L* = {length}: "
                 + ", ".join(r["name"] for r in step2["reports"]))  # fmt: skip
    lines.append(f"fingerprint: the val reports' platform fingerprint equals the step-1 probe's ({_name(probe)}); platform rule {platform_rule}")
    lines += platform_check(reports, platform_rule)
    result["replanner_fails_less"] = {str(s): has_scale(first, s) for s in SIGMAS}
    for sigma in SIGMAS:
        if not has_scale(first, sigma):
            lines.append(f"at noise {sigma:g} the every-quarter replanner does not fail less than uniform mixing: runs learned there are not computed "
                         f"(the selection reads noise 0 only)")  # fmt: skip

    tables: dict[str, dict[str, dict]] = {variant: {} for variant in VARIANTS}
    candidates = [key for key in order if key[0] == SELECTABLE]
    descriptive = [key for key in order if key[0] != SELECTABLE]
    chosen: dict[str, tuple] = {}
    biases: dict[str, dict] = {}

    def cell_text(c: dict) -> str:
        learned = "not computed" if c["learned"] is None else f"{c['learned']} of {c['runs']}"
        return (f"mean {c['mean']:.4f}, 95% interval [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}] over {c['runs']} seeds, IQM {c['iqm']:.4f}, "
                f"learned {learned}, diverged {c['diverged']}")  # fmt: skip

    def table_line(label: str, r: dict) -> str:
        other = "; ".join(f"noise {float(s):g}, descriptive: {cell_text(c)}" for s, c in r["by_noise"].items() if float(s) != 0.0)
        return f"  {label:44} noise 0: {cell_text(r)}; {other}" + ("" if r["qualified_at_step1"] else " [not qualified at step 1]")

    for variant in VARIANTS:
        lines.append(f"{variant}, {SELECTABLE}: {len(candidates)} candidates, the CLAUDE.md candidate set, both critic constructions; "
                     f"selected on the noise-0 mean over the {len(seeds)} val seeds, every run counted")  # fmt: skip
        for key in candidates:
            label = _cell_label(key)
            tables[variant][label] = row(by_key[key], variant, seeds) | {"qualified_at_step1": label not in unqualified, "selectable": True}
            lines.append(table_line(label, tables[variant][label]))
        best = chosen[variant] = min(candidates, key=lambda key: (tables[variant][_cell_label(key)]["mean"], candidates.index(key)))
        lines.append(f"  chosen for {variant}: {_cell_label(best)}" + ("" if _cell_label(best) not in unqualified else ", flagged as not qualified at step 1"))
        bias = biases[variant] = selection_bias([[_cell(by_key[key], variant, 0.0)[0][seed] for seed in seeds] for key in candidates])
        lines.append(f"  selection bias for {variant}, descriptive, the selection unchanged: best of {bias['candidates']} candidates, the val seeds "
                     f"resampled {bias['resamples']} times at seed {bias['seed']}; mean of (the best-in-resample mean minus that candidate's "
                     f"full-sample mean) {bias['mean']:+.4f}, 95% percentile interval [{bias['ci95'][0]:+.4f}, {bias['ci95'][1]:+.4f}]")  # fmt: skip
        for condition in dict.fromkeys(key[0] for key in descriptive):
            rows = [key for key in descriptive if key[0] == condition]
            lines.append(f"{variant}, {condition}: {len(rows)} configurations, descriptive within-agent rows (condition against condition "
                         f"for this agent), never selectable and never run at test")  # fmt: skip
            for key in rows:
                label = _cell_label(key)
                tables[variant][label] = row(by_key[key], variant, seeds) | {"qualified_at_step1": label not in unqualified, "selectable": False}
                lines.append(table_line(label, tables[variant][label]))

    curve: dict[str, dict] = {}
    for key in candidates:
        points = {str(s): difference(*paired_values(by_key[key], by_key[key], s, seeds)) for s in SIGMAS}
        curve[_cell_label(key)] = {s: {k: v for k, v in p.items() if k != "d"} for s, p in points.items()}
    constructions = {"coupled critic": [k for k in candidates if k[4] == 1.0],
                     "decoupled critic": [k for k in candidates if k[4] != 1.0 or (k[1] == "fixed" and k[2] == 0.0)]}  # fmt: skip
    for construction, keys in constructions.items():
        lines.append(f"matched-temperature curve, {construction} (selection seeds, descriptive): OC-SAC minus SAC per val seed, both agents at "
                     f"one configuration, a diverged run at the pooled worst; 95% t-interval over {len(seeds)} seeds; fixed 0 has no entropy bonus "
                     f"and stands in both curves")  # fmt: skip
        for key in keys:
            label = _cell_label(key)
            lines.append(f"  {label:44} " + "; ".join(f"noise {float(s):g}: mean {p['mean']:+.4f}, 95% interval [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}], "
                                                      f"IQM {p['iqm']:+.4f}" for s, p in curve[label].items())  # fmt: skip
                         + ("" if label not in unqualified else " [not qualified at step 1]"))

    matched: dict[str, float | None] = {}
    for variant in VARIANTS:
        key, label = chosen[variant], _cell_label(chosen[variant])
        if key[1] == "fixed":
            matched[variant] = key[2]
            lines.append(f"matched alpha for {variant}'s selection {label}: {_number(key[2])} (its fixed temperature)")
        else:
            r = tables[variant][label]
            matched[variant] = r["median_last_window_alpha"]
            value = "none, no completed run" if matched[variant] is None else _number(matched[variant])
            lines.append(f"matched alpha for {variant}'s selection {label}: {value} (median of the last training window's temperature over "
                         f"{r['completed_runs_with_alpha']} completed runs)")  # fmt: skip
    differ = chosen["oc-sac"][4] != chosen["sac"][4]
    lines.append(("the two selections differ in critic construction (" + ", ".join(f"{v}: {_construction(chosen[v])}" for v in VARIANTS)
                  + "); the tuned verdict says so") if differ else f"both selections use the {_construction(chosen['oc-sac'])} critic")  # fmt: skip
    selected = {variant: {k: by_key[chosen[variant]]["sac_config"][variant][k] for k in PER_AGENT_FIELDS} for variant in VARIANTS}
    for variant in VARIANTS:
        if configuration(cell_overrides(chosen[variant])) != selected[variant]:
            raise ValueError(f"{variant}'s selection {_cell_label(chosen[variant])} trained at {selected[variant]}, which its launch settings do not reproduce")
    result |= {"tables": tables, "curve": curve, "chosen": {v: _cell_label(chosen[v]) for v in VARIANTS}, "selection_bias": biases,
               "selected_configuration": selected, "matched_alpha": matched, "constructions_differ": differ,
               "shared_settings": {k: v for k, v in first["sac_config"]["oc-sac"].items() if k not in CONFIGURATION_KEYS and k != "entropy"}}  # fmt: skip
    end = [f"platform: {first['platform']}", f"platform_fingerprint: {first['platform_fingerprint']}", f"val_commit: {commit}", *tail,
           "each chosen mean is the lowest of its candidates on these seeds, biased low by the choice itself, and is not evidence for any claim"]  # fmt: skip
    if any(alpha is None for alpha in matched.values()):
        lines.append("STOP for the owner: a learned selection with no completed run gives no matched alpha, so its companion arm cannot be set")
        return lines + end, result | {"failed": True}

    bound = result["bias_bound"] = bias_bound(list(by_key.values()), {v: by_key[chosen[v]] for v in VARIANTS}, matched)
    lines.append("bias bound (arena/2026-11-24-design-outcome.md, section 1, one rule for coupled and decoupled selections, decisions/2026-11-29.md): "
                 "B_i = alpha_i (H_max,i - H_floor,i) / reward_scale, alpha_i the matched alpha")  # fmt: skip
    for variant, b in bound["agents"].items():
        realised = "not computed, no completed run at noise 0" if b["realised_share"] is None else f"{b['realised_share']:.4f}"
        lines.append(f"  {variant} at {_cell_label(chosen[variant])}: alpha {_number(b['alpha'])}, H_max {b['maximum']:.4f}, H_floor {b['floor']:.4f}, "
                     f"reward_scale {b['reward_scale']:g} -> B = {b['bound']:.4f}; realised share alpha (mean evaluation entropy at noise 0 - H_floor) / "
                     f"reward_scale = {realised} (descriptive)")  # fmt: skip
    lines.append(f"  max_i B_i = {bound['max']:.4f} against m = {MARGIN:g} -> {'PASS' if bound['passes'] else 'NOT TESTED'}")
    if not bound["passes"]:
        lines.append("line B's test arms are not tested: max_i B_i < m, so neither agent's entropy bonus at its selection can move the failure rate "
                     "by m; no test launch is proposed and no test seed is spent")  # fmt: skip
        lines += [f"test launch {name}: not tested (max_i B_i < m)" for name in ARMS]
        return lines + end, result | {"not_tested": True, "failed": True}
    if bound["effectively_none"]:
        lines.append(f"  min_i B_i < m <= max_i B_i (B below m for {', '.join(bound['effectively_none'])}): the tuned comparison is reported as "
                     f"\"entropy against effectively none\", and the entropy-space reading comes from the matched arms alone")  # fmt: skip

    size = sizing(*paired_values(by_key[chosen["oc-sac"]], by_key[chosen["sac"]], 0.0, seeds))
    lines.append(f"sizing (noise 0, the two selected rows, pooled-worst imputation): SD OC-SAC {size['sd_oc_sac']:.4f}, SD SAC {size['sd_sac']:.4f}, "
                 f"paired SD {size['sd_paired']:.4f}, rho {'undefined' if size['rho'] is None else format(size['rho'], '.3f')}; "
                 f"sigma_d = {size['inflation']:.4f} x max(paired SD, sqrt(SD OC-SAC^2 + SD SAC^2)) = {size['sigma_d']:.4f}; n = {size['n']}"
                 + (f", capped at {size['cap']} (2n + 2 jobs on {NODE_CORES} cores): planned power {size['planned_power']:.3f} at a true difference of 0"
                    if size["capped"] else " (at least 80% planned power at a true difference of 0)"))  # fmt: skip
    test = load_tiers(ROOT / "seeds.yaml")["test"]
    n = size["n"]
    if len(ARMS) * n > len(test):
        raise ValueError(f"{len(ARMS)} blocks of {n} test seeds do not fit the test tier [{test.start}, {test.stop - 1}]")
    blocks = {name: list(range(test.start + i * n, test.start + (i + 1) * n)) for i, name in enumerate(ARMS)}
    arms = [_arm("primary", blocks["primary"], length, own={variant: cell_overrides(chosen[variant]) for variant in VARIANTS})]
    for variant in VARIANTS:
        label = _cell_label(chosen[variant])
        if label in unqualified:
            arms[0]["flags"].append(f"{variant}'s selection {label} was not qualified at step 1")
    if differ:
        arms[0]["flags"].append("the two selections differ in critic construction")
    if bound["effectively_none"]:
        arms[0]["flags"].append(f"entropy against effectively none (B_i below m for {', '.join(bound['effectively_none'])})")
    for variant in VARIANTS:
        name, key = f"matched-{variant}", chosen[variant]
        shared = {"temperature": "fixed", "alpha": matched[variant]} | ({"critic_entropy": key[4]} if key[4] != 1.0 else {})
        arm = _arm(name, blocks[name], length, shared=shared)
        if chosen["oc-sac"] == chosen["sac"]:
            arm |= {"launched": False, "reason": "both agents selected the same configuration, so no companion runs"}
        elif matched[variant] == 0.0:
            arm |= {"launched": False, "reason": "its matched alpha is 0, where the two agents are identical and the contrast is 0; "
                                                 "the attribution reads from the other arm alone"}  # fmt: skip
        if _cell_label(key) in unqualified:
            arm["flags"].append(f"{variant}'s selection {_cell_label(key)} was not qualified at step 1")
        arms.append(arm)
    for arm in arms:
        what = "both agents at their own selections" if arm["arm"] == "primary" else f"both agents at {arm['arm'][len('matched-'):]}'s selection"
        if not arm["launched"]:
            lines.append(f"test launch {arm['arm']} ({what}): not launched, {arm['reason']}; its seeds {arm['seeds'][0]}-{arm['seeds'][-1]} stay unused")
            continue
        lines.append(f"test launch {arm['arm']} ({what}), seeds {arm['seeds'][0]}-{arm['seeds'][-1]}: {' '.join(arm['settings'])}"
                     + "".join(f" [{flag}]" for flag in arm["flags"]))  # fmt: skip
        lines.append(f"  experiments/train_agent.py {' '.join(arm['arguments'])}")
    result |= {"sizing": size, "test": {"first_seed": test.start, "episodes": TEST_EPISODES, "sigmas": list(SIGMAS), "margin": MARGIN}, "arms": arms,
               "failed": False}  # fmt: skip
    return lines + end, result


def main() -> int:
    parser = _Parser(description="Line B's val selection under CLAUDE.md's rule, from one val report per configuration.")
    parser.add_argument("reports", type=Path, nargs="+", help="one val report per configuration of step-1 design 2026-11-30")
    parser.add_argument("--step1", type=Path, required=True, help="the step-1 checker's printout, whose last line is its verdict")
    parser.add_argument("--step2", type=Path, required=True, help="the step-2 checker's printout on the 19 step-1 reports at L*, whose last line is its result")
    parser.add_argument("--probe", type=Path, required=True, help="the step-1 probe report of the cluster, whose job fingerprint val must carry")
    parser.add_argument("--out", type=Path, required=True, help="the folder the printout is written to, as selection_<L*>.txt, never overwritten")
    args = parser.parse_args()
    try:
        digests = {path.name: sha256_file(path) for path in [args.step1, args.step2, args.probe, *args.reports]}
        step1 = step1_result(args.step1.read_text(encoding="utf-8"))
        path = printout_path(args.out, step1["length"])
        probe = json.loads(args.probe.read_text(encoding="utf-8"))
        probe["_path"] = str(args.probe)
        reports = []
        for report_path in args.reports:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["_path"] = str(report_path)
            reports.append(report)
        lines, result = select(reports, step1, checker_result(args.step2.read_text(encoding="utf-8")), probe, digests,
                               code_state(reports[0]["git"]["commit"]))  # fmt: skip
        text = "\n".join([*lines, json.dumps(result)]) + "\n"
        args.out.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:  # a printout is never overwritten
            handle.write(text)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
    print(text, end="")
    print(f"printout written to {path}", file=sys.stderr)
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
