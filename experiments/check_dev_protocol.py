"""The pass/fail checks of the dev protocol before val, computed from training reports.

    python experiments/check_dev_protocol.py step1 --planner runs/planner/<report>.json runs/train/<report>.json ...   # the six step-1 reports
    python experiments/check_dev_protocol.py step2 runs/train/<report>.json ...   # every dev-check report, step-1 temperature-0 ones included
    python experiments/check_dev_protocol.py step2 --design 2026-11-30b runs/train/<report>.json ...   # step-1 reports of a design, under its platform rule

Step 1 reads its design (instances, lengths, seeds, the agent configurations it trains
and the platform rule) from the committed table step1_designs.json, by name (--design).
The 2026-11-26 design is the owner's six launches (arena/2026-11-25-step1-outcome.md §3-4:
c-given only, dev seeds 0-4, fixed temperature 0, class sizes (2, 2) and (8, 5, 4, 2, 1)
at 12 000, 24 000 and 48 000 decisions, one platform fingerprint for every job). The
2026-11-30 design (arena/2026-11-28-step1-redesign-outcome.md) trains every val
candidate on dev seeds 0-39 at four lengths on (8, 5, 4, 2, 1), on Modal, where jobs
land on different CPUs: its platform rule is that every job's fingerprint lies in the set
a probe report (--probe, one per workspace) recorded for that workspace. The 2026-11-30b
design is 2026-11-30 with the probe-set-arithmetic platform rule, fixed after 2026-11-30's
step-1 check returned DEFECT (its disclosures): a job outside the probe set also counts as
inside when its recorded fingerprint fields, which must reproduce its own fingerprint,
equal a probe job's in every field but `platform` and `distributions_sha256`, the hash of
the installed-package list, which a failed read of package metadata changes while the
arithmetic stays the probe's; each such job is printed as a note. Every report is
from one clean commit at noise 0 with the default delay and lam. It decides, in this
order:
  1. Reference: the planner-restart report at (8, 5, 4, 2, 1), from the same code, at
     the planner's own steps and random starts and at least 5 planner seeds, must plan a
     gain over uniform and put the spread over planner seeds below 0.02 of it; otherwise
     REFERENCE NOT ESTABLISHED. It measures the planned-once prediction from the nominal
     start, a proxy for the replanner's restart error on the evaluation episodes.
  2. DEFECT, a stop with no fallback, on any of: (a) at fixed temperature 0, where the
     two agents are identical by construction, the two agents of a seed differ in a weight
     hash (the first differing stage is named) or in whether, where and how they diverged;
     (b) a (variant, seed, instance) differs across lengths at initialisation, or after
     the first window where the two lengths ran on one platform fingerprint (on different
     fingerprints the first-window hashes are reported, not compared), or, at a fixed
     temperature, where a shorter run is a prefix of a longer one, diverges in one length
     without diverging at the same decision in every length that reaches it; a pair not
     trained in one process one job after the other; a replanner that does not fail less
     than uniform mixing; a platform-rule breach (one fingerprint for all, or a job outside
     its workspace's probe set) or a canary that is not the full one; baselines or
     evaluation episodes that differ between the reports of an instance; different seed
     sets; different commits or code diffs.
  3. Convergence. Per seed, g = (U - A) / (U - R), with U uniform mixing and R the
     every-quarter replanner on the report's own episodes, from OC-SAC (equal to SAC once
     (a) holds). A diverged run gets g = min(0, the lowest g of the other runs of its
     report) and has not learned; learned means g > 0.5. With n seeds, a(n) = max(1,
     floor(n / 10)) and half = ceil(n / 2). For a step L -> L', d = g(L') - g(L) per seed
     and I its two-sided 95% t-interval: EQUIV if I lies inside (-0.05, 0.05), RISING if
     its lower end is at least 0.05, DECLINING if its upper end is at most -0.05, and
     INCONCLUSIVE otherwise. A step passes when it is EQUIV, the learned counts differ by
     at most a(n), at least half the runs learned at L, and at most a(n) runs diverged at
     each length. An instance converges at 12 000 when 12->24, 24->48 and 12->48 all
     pass, otherwise at 24 000 when 24->48 passes, and otherwise not at all; in general
     the shortest length such that every step between lengths at or above it passes, which
     is the same rule. With temperatures above 0 the two agents differ, so each agent is
     checked on its own g. L* is the maximum over configurations, agents and instances.
An instance that does not converge stops the work for the owner, with the reason read
from its 24->48 step, first that applies: DIVERGING (more than a(n) diverged runs),
DECLINING (an interval or a learned count that falls by more than a(n)),
FLAT_BELOW_MAJORITY (equivalent, fewer than half learned, no count rise), RISING (an
interval or a learned count that rises), UNDECIDED (inconclusive). No default length is
ever returned. L* is qualified only for the condition the six launches ran in.

Step 2 checks each report of the dev check, all from one commit and code state, with no
two reports of the same instance, condition, length and temperature setting:
  fixed temperatures hold (to float32 precision, the precision the agent stores them in);
  a learned temperature stays at least 0.1 nats inside both clamp edges in every window
  and at evaluation (the window values are means, which can hide a temperature held at the
  clamp for most of a window, hence the margin), ends within 0.1 of the reachable range
  from its target (last entropy window) and settles (log temperature varies by less than 1
  nat over the last quarter of windows); no run diverged; and every job carries the one
  full-canary platform fingerprint. Given a design (--design), step 2 refuses reports that
  are not that design's (configuration, instance and length), and under the
  probe-set-arithmetic rule the jobs count as one platform when their recorded fingerprint
  fields, each reproducing its own job's fingerprint, are equal in every field but `platform`
  and `distributions_sha256`. The jobs off the most common job fingerprint are printed as
  notes with their count. The launch-driver fingerprints a report records are not compared,
  as step 1's probe-set rules do not compare them; their count is printed as a note.
  Without a design, or under another platform rule,
  every job and launch carries one fingerprint. It also reports, without failing, how far above each
  agent's computed entropy floor its lowest-entropy run sits (a correct agent whose optimum
  rotates over classes never visits the floor, which is a property of the policy class and
  is unit-tested), and whether the fixed grid must widen upward (either agent's mean class
  entropy at evaluation below 0.9 log M at temperature 3) or downward (either agent's above
  0.1 log M at temperature 0.01; arena/2026-11-23-temperature-outcome.md and
  arena/2026-11-28-line-b-prereg-open-fields-outcome.md, D5), which the owner applies.
  Its result names the design it was given (null without one) and lists every report's
  name, length, instance and configuration, so the val launcher and
  experiments/val_selection.py can require step 2 to have checked all 19 step-1
  configurations at L* and nothing else.
Prints every check and exits 0 if all pass and 1 otherwise, malformed input included;
numbers come only from the reports given.
"""

import argparse
import hashlib
import inspect
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from stats import t_quantile
from train_agent import CONDITIONS, REPLANNER, REPORT_SCHEMA, VARIANTS, pairing_defects

DESIGNS = Path(__file__).resolve().parent / "step1_designs.json"
DEFAULT_DESIGN = "2026-11-26"
DELTA = 0.05  # equivalence margin on the change in g, from the operations outcome
REFERENCE_INSTANCE = (8, 5, 4, 2, 1)
MIN_PLANNER_SEEDS = 5
SPREAD_LIMIT = 0.02  # planner-restart spread, as a share of the gain over uniform
BASELINE_TOLERANCE = 1e-12
CLAMP_MARGIN = 0.1  # nats inside each clamp edge a learned temperature's window mean must stay
HASH_STAGES = ("initial", "after_first_window", "final")
ARITHMETIC_IGNORED = ("platform", "distributions_sha256")  # the fingerprint fields probe-set-arithmetic lets a job differ from a probe job in


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        sys.exit(1)


def load_design(name: str, path: Path = DESIGNS) -> dict:
    """One named step-1 design from the committed design table, with its instances and cell keys as tuples."""
    designs = json.loads(path.read_text(encoding="utf-8"))
    if name not in designs:
        raise ValueError(f"unknown step-1 design {name!r}; known: {sorted(designs)}")
    design = dict(designs[name])
    design["name"] = name
    design["instances"] = [tuple(sizes) for sizes in design["instances"]]
    design["lengths"] = [int(length) for length in design["lengths"]]
    cells = []
    for cell in design["cells"]:
        cell = dict(cell)
        cell.setdefault("condition", design.get("condition"))
        cells.append(cell)
    design["cells"] = cells
    return design


def _cell_key(cell: dict) -> tuple:
    """(condition, temperature, alpha or None, target_fraction or None, critic_entropy) identifies an agent configuration."""
    critic = float(cell.get("critic_entropy", 1.0))
    if cell.get("temperature") == "fixed":
        return (cell.get("condition"), "fixed", float(cell.get("alpha", 0.0)), None, critic)
    return (cell.get("condition"), "auto", None, float(cell.get("target_fraction")), critic)


def _report_cell_key(report: dict) -> tuple:
    cfg = report["sac_config"]["oc-sac"]
    return _cell_key({"condition": report.get("condition"), "temperature": cfg["temperature"], "alpha": cfg.get("alpha"),
                      "target_fraction": cfg.get("target_fraction"), "critic_entropy": cfg.get("critic_entropy", 1.0)})  # fmt: skip


def _cell_label(key: tuple) -> str:
    condition, temperature, alpha, fraction, critic = key
    label = f"{condition} fixed {alpha:g}" if temperature == "fixed" else f"{condition} learned c={fraction:g}"
    return label if critic == 1.0 else f"{label} critic-entropy {critic:g}"


def _load(paths: list[Path]) -> list[dict]:
    reports = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        report["_path"] = str(path)
        reports.append(report)
    return reports


def _instance(report: dict) -> tuple[int, ...]:
    return tuple(report["class_structure"]["class_sizes"])


def _quarters(report: dict) -> int:
    return report["sac_config"]["oc-sac"]["total_quarters"]


def _name(report: dict) -> str:
    return Path(report["_path"]).name


def _runs(report: dict, variant: str) -> dict[int, dict]:
    """The completed (not diverged) runs of one variant without noise, by seed."""
    return {r["seed"]: r for r in report["runs"] if r["variant"] == variant and r["sigma"] == 0.0 and "diverged" not in r}


def _all_runs(report: dict, variant: str) -> dict[int, dict]:
    """Every run of one variant without noise, diverged ones included, by seed."""
    return {r["seed"]: r for r in report["runs"] if r["variant"] == variant and r["sigma"] == 0.0}


def _require_one(reports: list[dict], what: str, value) -> None:
    """Refuse a report set whose members differ in `value` (a commit and code diff, for one)."""
    seen: dict[str, list[str]] = {}
    for report in reports:
        seen.setdefault(json.dumps(value(report)), []).append(_name(report))
    if len(seen) > 1:
        raise ValueError(f"the reports differ in {what}: " + "; ".join(", ".join(names) for names in seen.values()))


def _code_state(report: dict):
    git = report.get("git") or {}
    return git.get("commit"), git.get("code_diff_sha256")


def _step1_cells(reports: list[dict], design: dict) -> dict[tuple, dict]:
    """(cell key, instance, length) -> its one report, after checking the reports are exactly the design."""
    wanted = {_cell_key(cell) for cell in design["cells"]}
    cells = {}
    for report in reports:
        if report.get("report_schema") != REPORT_SCHEMA:
            raise ValueError(f"{_name(report)} has report schema {report.get('report_schema')}, not {REPORT_SCHEMA}")
        key = _report_cell_key(report)
        if key not in wanted:
            raise ValueError(f"{_name(report)} is a {_cell_label(key)} launch, which design {design['name']} does not include "
                             f"(its configurations: {', '.join(_cell_label(k) for k in sorted(wanted, key=str))})")  # fmt: skip
        if any(report["sac_config"]["sac"].get(k) != report["sac_config"]["oc-sac"].get(k) for k in ("temperature", "alpha", "target_fraction", "critic_entropy")):
            raise ValueError(f"{_name(report)}: the two agents have different temperature settings")
        if report["args"]["tier"] != "dev" or report["args"]["sigmas"] != [0.0]:
            raise ValueError(f"{_name(report)} must be a dev-tier launch at noise 0 only")
        if report["args"]["seeds"] != design["seeds"] or report["condition"] != key[0]:
            raise ValueError(f"{_name(report)} must be a {key[0]} launch on dev seeds {design['seeds']}")
        if report["args"]["delay"] is not None or report["args"]["lam"] is not None:
            raise ValueError(f"{_name(report)} must use the default delay and lam")
        if report["git"]["dirty"] is not False:
            raise ValueError(f"{_name(report)} ran from uncommitted code")
        slot = (key, _instance(report), _quarters(report))
        if slot in cells:
            raise ValueError(f"two reports for {_cell_label(key)} on instance {list(slot[1])} at {slot[2]} decisions: {_name(cells[slot])} and {_name(report)}")
        cells[slot] = report
    expected = {(key, sizes, length) for key in wanted for sizes in design["instances"] for length in design["lengths"]}
    if set(cells) != expected:
        missing = sorted((_cell_label(k), list(s), l) for k, s, l in expected - set(cells))
        extra = sorted((_cell_label(k), list(s), l) for k, s, l in set(cells) - expected)
        raise ValueError(f"step 1 design {design['name']} needs exactly one report per configuration in {[_cell_label(k) for k in sorted(wanted)]}, "
                         f"instance in {[list(s) for s in design['instances']]} and length in {design['lengths']}; missing {missing}, unexpected {extra}")  # fmt: skip

    def config(report: dict) -> list:
        return [{k: v for k, v in report["sac_config"][variant].items() if k not in ("total_quarters", "alpha_lr", "entropy")} for variant in VARIANTS]

    by_cell: dict[tuple, list[dict]] = {}
    for (key, _, _), report in cells.items():
        by_cell.setdefault(key, []).append(report)
    for key, members in by_cell.items():
        for report in members[1:]:
            if config(report) != config(members[0]) or report["args"]["set"] != members[0]["args"]["set"]:
                raise ValueError(f"{_name(report)} and {_name(members[0])} differ in agent configuration beyond the run length")
    for report in reports:
        if report["sac_config"]["sac"]["total_quarters"] != _quarters(report):
            raise ValueError(f"{_name(report)}: the two agents trained for different lengths")
    return cells


def _reference(planner: dict, git: dict) -> tuple[bool, str]:
    """Whether the planner-restart report establishes the replanner as the reference at REFERENCE_INSTANCE.

    The report must come from the step-1 code, compare at least MIN_PLANNER_SEEDS planner
    seeds and plan a gain over uniform. It measures the spread of the planned-once
    prediction from the nominal start, a proxy for the replanner's restart error on the
    evaluation episodes, which no report measures.
    """
    from ocmdp.baselines.oracle import FullInformationOracle

    defaults = inspect.signature(FullInformationOracle.__init__).parameters
    args = planner["args"]
    if args.get("class_sizes") != list(REFERENCE_INSTANCE):
        raise ValueError(f"the planner report must be at class sizes {list(REFERENCE_INSTANCE)}, got {args.get('class_sizes')}")
    if args["steps"] != defaults["steps"].default or args["random_starts"] != defaults["n_random"].default:
        raise ValueError(f"the planner report must use the planner's own {defaults['steps'].default} steps and "
                         f"{defaults['n_random'].default} random starts")  # fmt: skip
    if args["planner_seeds"] < MIN_PLANNER_SEEDS:
        raise ValueError(f"the planner report must compare at least {MIN_PLANNER_SEEDS} planner seeds, got {args['planner_seeds']}")
    if (planner["git"]["commit"], planner["git"]["code_diff_sha256"]) != (git["commit"], git["code_diff_sha256"]):
        raise ValueError("the planner report must come from the commit and code the step-1 reports ran")
    if not planner["uniform"] > min(planner["planned_failure_rate"]):
        raise ValueError("the planner report plans no gain over uniform mixing")
    share = planner["spread_share_of_gain_over_uniform"]
    ok = 0.0 <= share < SPREAD_LIMIT
    return ok, f"reference: planner-restart spread at {list(REFERENCE_INSTANCE)} is {share:.4f} of the gain over uniform (limit {SPREAD_LIMIT}) -> {'PASS' if ok else 'REFERENCE NOT ESTABLISHED'}"


def _first_difference(a: dict, b: dict) -> str | None:
    """The first weight-hash stage at which two runs differ, or how their divergence differs; None if they agree."""
    if "diverged" in a or "diverged" in b:
        same = (a.get("diverged"), a.get("diverged_at_decision")) == (b.get("diverged"), b.get("diverged_at_decision"))
        return None if same else "divergence (one run diverged, or at another decision or with another message)"
    return next((stage for stage in HASH_STAGES if a["parameter_sha256"].get(stage) != b["parameter_sha256"].get(stage)), None)


def probe_fingerprints(probes: list[dict]) -> dict[str, set[str]]:
    """platform label -> the set of job fingerprints its probe report recorded (the probe-set platform rule)."""
    sets: dict[str, set[str]] = {}
    for probe in probes:
        label = probe.get("platform")
        if not label:
            raise ValueError(f"probe {_name(probe)} records no platform label")
        sets.setdefault(label, set()).update(r["host"]["fingerprint"]["platform_fingerprint"] for r in probe["runs"] if "fingerprint" in r.get("host", {}))
    return sets


def _arithmetic_fields(fingerprint: dict) -> dict | None:
    """A job's recorded fingerprint fields less ARITHMETIC_IGNORED; None unless the recorded fields reproduce its platform_fingerprint.

    train_agent.platform_fields hashes every field but `platform`, as sorted JSON, so fields
    that reproduce the hash are the whole record: no field left out of it can differ.
    """
    hashed = {k: v for k, v in fingerprint.items() if k not in ("platform", "platform_fingerprint")}
    if hashlib.sha256(json.dumps(hashed, sort_keys=True).encode()).hexdigest() != fingerprint.get("platform_fingerprint"):
        return None
    return {k: v for k, v in hashed.items() if k not in ARITHMETIC_IGNORED}


def probe_arithmetic_fields(probes: list[dict]) -> dict[str, list[dict]]:
    """platform label -> the distinct _arithmetic_fields of its probe jobs whose fields reproduce their fingerprint (the probe-set-arithmetic rule)."""
    fields: dict[str, list[dict]] = {}
    for probe in probes:
        known = fields.setdefault(probe.get("platform"), [])
        for run in probe["runs"]:
            own = _arithmetic_fields(run["host"]["fingerprint"]) if "fingerprint" in run.get("host", {}) else None
            if own is not None and own not in known:
                known.append(own)
    return fields


def _fingerprint_defects(reports: list[dict], design: dict, probes: dict[str, set[str]], probe_fields: dict[str, list[dict]]) -> tuple[list[str], list[str]]:
    """Defects and notes from the platform rule: 'one' fingerprint for all, or each report's jobs inside its workspace's probe set.

    Under 'probe-set-arithmetic' a job outside the probe set counts as inside when its
    _arithmetic_fields equal a probe job's of that workspace, and is noted.
    """
    defects, notes = [], []
    if design["platform_rule"] == "one":
        fingerprints = {r["host"]["fingerprint"]["platform_fingerprint"] for report in reports for r in report["runs"]}
        fingerprints |= {report["platform_fingerprint"] for report in reports}
        if len(fingerprints) != 1:
            defects.append(f"jobs and launches carry {len(fingerprints)} platform fingerprints, not one")
    else:
        arithmetic = design["platform_rule"] == "probe-set-arithmetic"
        admitted_jobs, admitted_reports = 0, 0
        for report in reports:
            label = report.get("platform")
            if label not in probes:
                defects.append(f"{_name(report)} ran on platform {label!r}, for which no probe report was given")
                continue
            own = {r["host"]["fingerprint"]["platform_fingerprint"] for r in report["runs"]}
            outside = own - probes[label]
            if arithmetic and outside:
                jobs = [r for r in report["runs"] if r["host"]["fingerprint"]["platform_fingerprint"] in outside]
                outside = {r["host"]["fingerprint"]["platform_fingerprint"] for r in jobs if _arithmetic_fields(r["host"]["fingerprint"]) not in probe_fields.get(label, [])}
                admitted = [r for r in jobs if r["host"]["fingerprint"]["platform_fingerprint"] not in outside]
                if admitted:
                    admitted_jobs, admitted_reports = admitted_jobs + len(admitted), admitted_reports + 1
                    notes.append(f"{_name(report)}: {len(admitted)} job(s) outside the probe set of {label} equal a probe job in every recorded fingerprint field "
                                 f"but {' and '.join(ARITHMETIC_IGNORED)}, counted inside by the probe-set-arithmetic rule: "
                                 + ", ".join(f"{r['variant']} seed {r['seed']}" for r in admitted))  # fmt: skip
            if outside:
                defects.append(f"{_name(report)}: {len(outside)} job fingerprint(s) outside the probe set of {label}")
            notes.append(f"{_name(report)}: {len(own)} fingerprint(s) on {label}, probe set of {len(probes[label])}")
        if arithmetic:
            notes.append(f"probe-set-arithmetic: {admitted_jobs} job(s) in {admitted_reports} report(s) counted inside, differing from a probe job "
                         f"in {' and '.join(ARITHMETIC_IGNORED)} alone")  # fmt: skip
    if any(not r["fingerprint_matches_launch"] for report in reports for r in report["runs"]) and design["platform_rule"] == "one":
        defects.append("a job's platform fingerprint does not match its launch's")
    if any(r["host"]["fingerprint"]["arithmetic_canary"]["size"] != "full" for report in reports for r in report["runs"]):
        defects.append("a job ran with a reduced arithmetic canary")
    return defects, notes


def _defects(cells: dict[tuple, dict], design: dict, probes: dict[str, set[str]], probe_fields: dict[str, list[dict]]) -> tuple[list[str], list[str]]:
    """Defects, and notes that are reported without failing (first-window hashes across differently placed jobs)."""
    defects, notes = [], []
    reports = list(cells.values())
    lengths = design["lengths"]
    seeds = {f"{_name(r)} {v}": sorted(_all_runs(r, v)) for r in reports for v in VARIANTS}
    if len({tuple(s) for s in seeds.values()}) != 1:
        defects.append(f"seed sets differ between reports or variants: {seeds}")
    for (key, sizes, length), report in sorted(cells.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2])):
        base = report["baselines"]["0.0"]
        if not np.mean(base["uniform"]["expected_failure_rate"]) > np.mean(base[REPLANNER]["expected_failure_rate"]):
            defects.append(f"{_name(report)}: the replanner does not fail less than uniform mixing, so g has no scale")
        if key[1] == "fixed" and key[2] == 0.0:  # at temperature 0 the two agents are identical by construction
            oc, sac = _all_runs(report, "oc-sac"), _all_runs(report, "sac")
            for seed in sorted(set(oc) & set(sac)):
                stage = _first_difference(oc[seed], sac[seed])
                if stage:
                    defects.append(f"(a) {list(sizes)} at {length}, seed {seed}: OC-SAC and SAC first differ at {stage}")
        defects += [f"pairing in {_name(report)}: {d}" for d in sorted(set(pairing_defects(report["runs"])) | set(report["pairing_defects"]))]
    cell_keys = sorted({key for key, _, _ in cells}, key=str)
    for key in cell_keys:
        prefix = key[1] == "fixed"  # at a fixed temperature a shorter run is a prefix of a longer one; a learned temperature's alpha_lr depends on the length
        for sizes in design["instances"]:
            for variant in VARIANTS:
                if prefix:
                    # a divergence before L appears, at the same decision, in every longer run, and none appears in a run of length L beyond L
                    for seed in design["seeds"]:
                        runs = {length: _all_runs(cells[(key, sizes, length)], variant).get(seed) for length in lengths}
                        diverged = {length: run["diverged_at_decision"] for length, run in runs.items() if run and "diverged" in run}
                        for length in lengths:
                            earlier = [d for d in diverged.values() if d <= length]
                            if earlier and diverged.get(length) != min(earlier):
                                defects.append(f"(b) {list(sizes)} {variant} seed {seed}: diverged at decision {min(earlier)} in one length "
                                               f"but not at the same decision in the {length} run")  # fmt: skip
                initial: dict[int, set] = {}
                first_window: dict[int, dict[str, set]] = {}  # seed -> fingerprint -> first-window hashes
                for length in lengths:
                    for seed, run in _runs(cells[(key, sizes, length)], variant).items():
                        initial.setdefault(seed, set()).add(run["parameter_sha256"]["initial"])
                        fp = run["host"]["fingerprint"]["platform_fingerprint"] if design["platform_rule"] != "one" else "one"
                        first_window.setdefault(seed, {}).setdefault(fp, set()).add(run["parameter_sha256"]["after_first_window"])
                for seed, hashes in sorted(initial.items()):
                    if len(hashes) != 1:
                        defects.append(f"(b) {list(sizes)} {variant} seed {seed}: initial weights differ across lengths")
                for seed, by_fp in sorted(first_window.items()):
                    # a learned temperature's alpha_lr depends on the run length, so its first window differs across lengths by design
                    if prefix and any(len(h) != 1 for h in by_fp.values()):
                        defects.append(f"(b) {list(sizes)} {variant} seed {seed}: first-window weights differ across lengths on one platform fingerprint")
                    elif prefix and len(by_fp) > 1:
                        notes.append(f"(b) {_cell_label(key)} {list(sizes)} {variant} seed {seed}: lengths ran on {len(by_fp)} fingerprints; first-window hashes not comparable")
            first = cells[(key, sizes, lengths[0])]
            for length in lengths[1:]:
                other = cells[(key, sizes, length)]
                for name in ("uniform", REPLANNER):
                    a = np.asarray(first["baselines"]["0.0"][name]["expected_failure_rate"])
                    b = np.asarray(other["baselines"]["0.0"][name]["expected_failure_rate"])
                    if a.shape != b.shape:
                        defects.append(f"baseline {name} on {list(sizes)} differs in shape between {_name(first)} and {_name(other)}")
                    elif np.max(np.abs(a - b)) > BASELINE_TOLERANCE:
                        if design["platform_rule"] == "one":
                            defects.append(f"baseline {name} on {list(sizes)} differs between {_name(first)} and {_name(other)}")
                        else:  # baseline jobs land on arbitrary CPUs; each report's g uses its own baselines, and the gap is reported
                            notes.append(f"baseline {name} on {list(sizes)} differs by up to {np.max(np.abs(a - b)):.2e} between {_name(first)} and {_name(other)}")
    if len({tuple(r["evaluation_episode_seeds"]) for r in reports}) != 1:
        defects.append("evaluation episodes differ between reports")
    if len({(r["git"]["commit"], r["git"]["code_diff_sha256"]) for r in reports}) != 1:
        defects.append("the reports ran from different commits or code diffs")
    fp_defects, fp_notes = _fingerprint_defects(reports, design, probes, probe_fields)
    return defects + fp_defects, notes + fp_notes


def _gain_shares(report: dict, variant: str = "oc-sac") -> tuple[dict[int, float], set[int]]:
    """Per seed g = (U - A) / (U - R) for one agent, a diverged run given min(0, the lowest other g); and the diverged seeds."""
    base = report["baselines"]["0.0"]
    uniform, replanner = np.mean(base["uniform"]["expected_failure_rate"]), np.mean(base[REPLANNER]["expected_failure_rate"])
    runs = _all_runs(report, variant)
    g = {seed: float((uniform - np.mean(r["expected_failure_rate"])) / (uniform - replanner)) for seed, r in runs.items() if "diverged" not in r}
    diverged = {seed for seed, r in runs.items() if "diverged" in r}
    imputed = min(0.0, min(g.values(), default=0.0))
    return {seed: g.get(seed, imputed) for seed in sorted(runs)}, diverged


def _classify(d: list[float]) -> tuple[str, float, float]:
    """The class of a mean change in g, with its two-sided 95% t-interval."""
    n = len(d)
    mean = float(np.mean(d))
    half = t_quantile(0.975, n - 1) * float(np.std(d, ddof=1)) / math.sqrt(n)
    lo, hi = mean - half, mean + half
    if -DELTA < lo and hi < DELTA:
        label = "EQUIV"
    elif lo >= DELTA:
        label = "RISING"
    elif hi <= -DELTA:
        label = "DECLINING"
    else:
        label = "INCONCLUSIVE"
    return label, lo, hi


def _step(short: dict, long: dict, variant: str = "oc-sac", majority: bool = True) -> dict:
    """Whether one step L -> L' passes for one agent, and if not, why: the first of DIVERGING, DECLINING, FLAT_BELOW_MAJORITY, RISING, UNDECIDED.

    `majority` requires at least half the runs to have learned (g > 0.5) at L. g is measured
    against the reward-optimal replanner, so the clause fits temperature 0 only: a converged
    soft policy at a high temperature can sit below 0.5 by construction. Designs whose rule
    is "fixed-0-only" apply it at fixed temperature 0 and nowhere else.
    """
    (g_short, div_short), (g_long, div_long) = _gain_shares(short, variant), _gain_shares(long, variant)
    seeds = sorted(g_short)
    n = len(seeds)
    allowed, half = max(1, n // 10), math.ceil(n / 2)
    k_short = sum(g_short[s] > 0.5 for s in seeds)
    k_long = sum(g_long[s] > 0.5 for s in seeds)
    d = [g_long[s] - g_short[s] for s in seeds]
    label, lo, hi = _classify(d)
    passes = label == "EQUIV" and abs(k_long - k_short) <= allowed and (k_short >= half or not majority) and max(len(div_short), len(div_long)) <= allowed
    if passes:
        reason = None
    elif max(len(div_short), len(div_long)) > allowed:
        reason = "DIVERGING"
    elif label == "DECLINING" or k_long < k_short - allowed:
        reason = "DECLINING"
    elif majority and label == "EQUIV" and k_short < half and k_long <= k_short + allowed:
        reason = "FLAT_BELOW_MAJORITY"
    elif label == "RISING" or k_long > k_short + allowed:
        reason = "RISING"
    else:
        reason = "UNDECIDED"
    return {"n": n, "mean": float(np.mean(d)), "sd": float(np.std(d, ddof=1)), "interval": [lo, hi], "class": label, "learned": [k_short, k_long], "diverged": [len(div_short), len(div_long)],
            "passes": passes, "reason": reason}  # fmt: skip


def converged_length(steps: dict[tuple[int, int], dict], lengths: list[int]) -> int | None:
    """The shortest length L such that every step between lengths at or above L passes; None if none does.

    For lengths (12k, 24k, 48k) this is the 26 November rule exactly: 12k needs 12->24, 24->48
    and 12->48; 24k needs 24->48. The longest length is never returned: nothing above it was
    measured, so convergence at it cannot be shown.
    """
    for candidate in lengths[:-1]:
        above = [length for length in lengths if length >= candidate]
        if all(steps[(a, b)]["passes"] for i, a in enumerate(above) for b in above[i + 1:]):
            return candidate
    return None


def step1(reports: list[dict], planner: dict, design: dict | None = None, probes: list[dict] | None = None) -> tuple[list[str], dict]:
    design = design or load_design(DEFAULT_DESIGN)
    probe_sets = probe_fingerprints(probes or [])
    probe_fields = probe_arithmetic_fields(probes or []) if design["platform_rule"] == "probe-set-arithmetic" else {}
    if design["platform_rule"] != "one" and not probe_sets:
        raise ValueError(f"design {design['name']} uses the probe-set platform rule and needs --probe reports")
    cells = _step1_cells(reports, design)
    lengths = design["lengths"]
    pairs = sorted(((a, b) for i, a in enumerate(lengths) for b in lengths[i + 1:]), key=lambda ab: (ab[1] - ab[0] != lengths[1] - lengths[0] and ab[0] == lengths[0], ab))
    pairs = [(a, b) for a, b in zip(lengths, lengths[1:])] + [ab for ab in pairs if ab not in set(zip(lengths, lengths[1:]))]  # adjacent steps first, then the spans
    conditions = sorted({key[0] for key, _, _ in cells})
    condition = conditions[0] if len(conditions) == 1 else "+".join(conditions)
    lines = []
    ok, line = _reference(planner, reports[0]["git"])
    lines.append(line)
    out = {"design": design["name"], "condition": condition}
    if not ok:
        return lines, {"verdict": "REFERENCE NOT ESTABLISHED", "length": None, "failed": True, **out}
    defects, notes = _defects(cells, design, probe_sets, probe_fields)
    lines += [f"DEFECT {d}" for d in defects] or ["defects: none ((a), (b), pairing, fingerprints, baselines, seeds, commits)"]
    lines += [f"note {n}" for n in notes]
    if defects:
        return lines, {"verdict": "DEFECT", "length": None, "failed": True, "defects": defects, **out}
    single = len(design["cells"]) == 1 and design["cells"][0].get("temperature") == "fixed" and float(design["cells"][0].get("alpha", 0.0)) == 0.0
    variants = ("oc-sac",) if single else tuple(VARIANTS)  # at temperature 0 SAC equals OC-SAC once (a) holds
    chosen, detail, failing, configuration = {}, {}, {}, {}
    fixed_zero_only = design.get("majority_rule") == "fixed-0-only"
    for key in sorted({k for k, _, _ in cells}, key=str):
        majority = not fixed_zero_only or (key[1] == "fixed" and key[2] == 0.0)
        for sizes in design["instances"]:
            for variant in variants:
                steps = {(a, b): _step(cells[(key, sizes, a)], cells[(key, sizes, b)], variant, majority) for a, b in pairs}
                tag = f"{list(sizes)}" if single else f"{_cell_label(key)} {variant} {list(sizes)}"
                for (a, b), s in steps.items():
                    lines.append(f"{tag} {a}->{b}: mean d {s['mean']:+.4f}, SD {s['sd']:.4f}, 95% interval [{s['interval'][0]:+.4f}, {s['interval'][1]:+.4f}] "
                                 f"{s['class']}, learned {s['learned'][0]} -> "
                                 f"{s['learned'][1]} of {s['n']}, diverged {s['diverged'][0]} and {s['diverged'][1]} -> {'PASS' if s['passes'] else 'FAIL'}")  # fmt: skip
                length = converged_length(steps, lengths)
                name = str(list(sizes)) if single else f"{_cell_label(key)} | {variant} | {list(sizes)}"
                detail[name] = {"length": length, "steps": {f"{a}->{b}": s for (a, b), s in steps.items()}}
                configuration[name] = _cell_label(key)
                chosen[name] = length
                if length is None:
                    failing[name] = steps[(lengths[-2], lengths[-1])]["reason"]
    drop = design.get("drop_rule")
    if failing and drop is None:
        for name, reason in failing.items():
            lines.append(f"{name} does not converge by {lengths[-1]}: {reason}. STOP for the owner.")
        return lines, {"verdict": "STOP", "length": None, "failed": True, "reasons": failing, "instances": detail, **out}
    if failing:
        # CLAUDE.md lets the candidate set only widen, so a configuration without an L* for either agent stays a val candidate of both,
        # trained at the L* of the qualified ones and flagged as not qualified, for both agents alike
        dropped = sorted({configuration[name] for name in failing})
        reference = _cell_label(_cell_key(drop["reference"]))
        for name, reason in failing.items():
            lines.append(f"{name} does not converge by {lengths[-1]}: {reason}; its configuration is flagged as not qualified for both agents")
        if reference in dropped or len(dropped) > drop["max_dropped"]:
            why = f"the reference configuration {reference} failed" if reference in dropped else f"{len(dropped)} configurations not qualified, more than {drop['max_dropped']}"
            lines.append(f"STOP for the owner: {why}.")
            return lines, {"verdict": "STOP", "length": None, "failed": True, "reasons": failing, "unqualified": dropped, "instances": detail, **out}
        kept = {name: length for name, length in chosen.items() if configuration[name] not in dropped}
        length = max(kept.values())
        lines.append(f"L* = {length}, qualified for {len({configuration[n] for n in kept})} configurations; not qualified, kept as val candidates of both agents "
                     f"and flagged: {', '.join(dropped)} (provisional until recorded in decisions/)")  # fmt: skip
        return lines, {"verdict": "CONVERGED", "length": length, "failed": False, "unqualified": dropped, "instances": detail, **out}
    length = max(chosen.values())
    lines.append(f"L* = {length}, qualified for condition {condition} only (provisional until recorded in decisions/)")
    return lines, {"verdict": "CONVERGED", "length": length, "failed": False, "instances": detail, **out}


def _own_entropy(run: dict, variant: str) -> float:
    spent = run["policy_entropy"]
    return spent["action"] if variant == "sac" else spent["action"] - spent["within_class"]  # class entropy with tied drugs


def _require_in_design(reports: list[dict], design: dict) -> None:
    """Refuse a report whose configuration, instance or length is not one of the design's."""
    wanted = {_cell_key(cell) for cell in design["cells"]}
    for report in reports:
        key = _report_cell_key(report)
        if key not in wanted or _instance(report) not in design["instances"] or _quarters(report) not in design["lengths"]:
            raise ValueError(f"{_name(report)} ({_cell_label(key)} on {list(_instance(report))} at {_quarters(report)} decisions) "
                             f"is not a report of design {design['name']}")  # fmt: skip


def _one_platform_arithmetic(reports: list[dict]) -> tuple[bool, list[str]]:
    """Whether step 2's jobs and launches are one platform under the probe-set-arithmetic rule, and the lines that say so.

    Every job's recorded fields must reproduce its own fingerprint (_arithmetic_fields) and
    be equal across jobs, so the jobs' fingerprints differ in ARITHMETIC_IGNORED alone. The
    jobs off the most common job fingerprint (ties to the lower hash) are the ones the rule
    admits, and are noted. The launch-driver fingerprints, which a report stores without
    their fields, are counted in a note and not compared, as in step 1's probe-set rules.
    """
    jobs = [run for report in reports for run in report["runs"] if "fingerprint" in run.get("host", {})]
    fields = [_arithmetic_fields(run["host"]["fingerprint"]) for run in jobs]
    classes: list[dict] = []
    for own in fields:
        if own is not None and own not in classes:
            classes.append(own)
    counts = Counter(run["host"]["fingerprint"]["platform_fingerprint"] for run in jobs)
    unreproduced = sum(own is None for own in fields)
    recorded = [report["platform_fingerprint"] for report in reports if report.get("platform_fingerprint")]
    launches = (f"note probe-set-arithmetic: {len(set(recorded))} launch-driver fingerprint(s) recorded by {len(recorded)} of {len(reports)} "
                f"report(s), not compared, as step 1's probe-set rules compare job fingerprints alone")  # fmt: skip
    if unreproduced or len(classes) != 1:
        return False, [f"platform: by the probe-set-arithmetic rule the jobs fall into {len(classes)} platform(s) by their recorded fields, "
                       f"and {unreproduced} job(s) record fields that do not reproduce their fingerprint; not one platform -> FAIL", launches]  # fmt: skip
    reference = min(counts, key=lambda fingerprint: (-counts[fingerprint], fingerprint))
    ignored = " and ".join(ARITHMETIC_IGNORED)
    lines, admitted, where = [], 0, 0
    for report in reports:
        off = [run for run in report["runs"] if "fingerprint" in run.get("host", {}) and run["host"]["fingerprint"]["platform_fingerprint"] != reference]
        if off:
            admitted, where = admitted + len(off), where + 1
            lines.append(f"note {_name(report)}: {len(off)} job(s) off the most common job fingerprint equal it in every recorded fingerprint field "
                         f"but {ignored}, counted as one platform by the probe-set-arithmetic rule: "
                         + ", ".join(f"{run['variant']} seed {run['seed']}" for run in off))  # fmt: skip
    lines.append(f"note probe-set-arithmetic: {admitted} job(s) in {where} report(s) counted as one platform with the most common job fingerprint, "
                 f"differing from it in {ignored} alone ({len(jobs)} jobs on {len(counts)} fingerprint(s))")  # fmt: skip
    lines.append(launches)
    return True, lines


def step2(reports: list[dict], design: dict | None = None) -> tuple[list[str], dict]:
    lines, failed, widen, narrow = [], False, False, False
    lowest: dict[tuple, float] = {}
    _require_one(reports, "commit or code state", _code_state)
    if design is not None:
        _require_in_design(reports, design)
    seen: dict[tuple, str] = {}
    for report in reports:
        cfg = report["sac_config"]["oc-sac"]
        key = (_instance(report), report.get("condition"), _quarters(report), cfg["temperature"], cfg["alpha"], cfg.get("target_fraction"), cfg.get("critic_entropy", 1.0))
        if key in seen:
            raise ValueError(f"two reports of the same instance, length and temperature setting: {seen[key]} and {_name(report)}")
        seen[key] = _name(report)
    if design is not None and design["platform_rule"] == "probe-set-arithmetic":
        one, platform_lines = _one_platform_arithmetic(reports)
        lines += platform_lines
        failed |= not one
    else:
        fingerprints = {report.get("platform_fingerprint") for report in reports}
        fingerprints |= {r["host"]["fingerprint"]["platform_fingerprint"] for report in reports for r in report["runs"] if "fingerprint" in r.get("host", {})}
        if len(fingerprints) != 1 or None in fingerprints:
            lines.append(f"platform: the reports and jobs carry {len(fingerprints)} platform fingerprints, not one -> FAIL")
            failed = True
    if any(r["host"]["fingerprint"]["arithmetic_canary"]["size"] != "full" for report in reports for r in report["runs"] if "fingerprint" in r.get("host", {})):
        lines.append("platform: a job ran with a reduced arithmetic canary -> FAIL")
        failed = True
    for report in reports:
        if report["condition"] not in CONDITIONS:
            raise ValueError(f"{_name(report)} has an unknown condition {report['condition']!r}")
        for run in report["runs"]:
            if "diverged" in run:
                lines.append(f"{_name(report)} {run['variant']} seed {run['seed']}: diverged ({run['diverged']}) -> FAIL")
                failed = True
        for variant in VARIANTS:
            cfg = report["sac_config"][variant]
            low, high = cfg["log_alpha_range"]
            for seed, run in sorted(_runs(report, variant).items()):
                key = (_instance(report), report["condition"], variant)
                lowest[key] = min(lowest.get(key, math.inf), _own_entropy(run, variant))
                label = f"{_name(report)} {variant} seed {seed}"
                if cfg["temperature"] == "fixed":
                    held = np.isclose([*run["alpha_path"], run["alpha_at_evaluation"]], cfg["alpha"], rtol=1e-6, atol=0.0)  # float32 storage
                    ok = bool(np.all(held))
                    lines.append(f"{label}: fixed temperature {cfg['alpha']} held -> {'PASS' if ok else 'FAIL'}")
                    failed |= not ok
                    continue
                logs = [math.log(a) for a in run["alpha_path"]] + [math.log(run["alpha_at_evaluation"])]
                inside = all(low + CLAMP_MARGIN < x < high - CLAMP_MARGIN for x in logs)
                span = run["entropy_range"]["maximum"] - run["entropy_range"]["floor"]
                tracking = abs(run["entropy_path"][-1] - run["entropy_range"]["target"]) / span
                tail = [math.log(a) for a in run["alpha_path"][-max(1, len(run["alpha_path"]) // 4):]]
                settling = max(tail) - min(tail)
                ok = inside and tracking < 0.1 and settling < 1.0
                lines.append(f"{label}: off the clamp {inside}, distance from target {tracking:.3f} of the range (limit 0.1), "
                             f"log-temperature range over the last quarter {settling:.3f} nats (limit 1) -> {'PASS' if ok else 'FAIL'}")  # fmt: skip
                failed |= not ok
            if cfg["temperature"] == "fixed" and cfg["alpha"] == 3.0:
                class_entropy = np.mean([r["policy_entropy"]["action"] - r["policy_entropy"]["within_class"] for r in _runs(report, variant).values()])
                below = bool(class_entropy < 0.9 * math.log(len(report["class_structure"]["class_sizes"])))  # a Python bool, so the result prints as JSON
                widen |= below
                lines.append(f"widening: {variant} on {list(_instance(report))} at alpha 3, mean class entropy {class_entropy:.3f} "
                             f"vs 0.9 log M -> {'widen the grid upward (owner)' if below else 'no widening'}")  # fmt: skip
            if cfg["temperature"] == "fixed" and cfg["alpha"] == 0.01:
                class_entropy = np.mean([r["policy_entropy"]["action"] - r["policy_entropy"]["within_class"] for r in _runs(report, variant).values()])
                above = bool(class_entropy > 0.1 * math.log(len(report["class_structure"]["class_sizes"])))  # a Python bool, so the result prints as JSON
                narrow |= above
                lines.append(f"widening: {variant} on {list(_instance(report))} at alpha 0.01, mean class entropy {class_entropy:.3f} "
                             f"vs 0.1 log M -> {'widen the grid downward (owner)' if above else 'no widening'}")  # fmt: skip
    for (sizes, condition, variant), reached in sorted(lowest.items()):
        report = next(r for r in reports if _instance(r) == sizes and r["condition"] == condition and _runs(r, variant))
        rng = next(iter(_runs(report, variant).values()))["entropy_range"]
        gap = (reached - rng["floor"]) / (rng["maximum"] - rng["floor"])
        lines.append(f"floor (reported, not gating): {variant} on {list(sizes)} ({condition}), lowest entropy reached sits {gap:.3f} "
                     f"of the range above the computed floor")  # fmt: skip
    checked = [{"name": _name(report), "length": _quarters(report), "instance": list(_instance(report)), "configuration": _cell_label(_report_cell_key(report))}
               for report in reports]  # fmt: skip
    return lines, {"failed": failed, "widen_upward": widen, "widen_downward": narrow, "design": design["name"] if design else None,
                   "lengths": sorted({r["length"] for r in checked}), "reports": checked}  # fmt: skip


def main() -> int:
    parser = _Parser()
    parser.add_argument("step", choices=("step1", "step2"))
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--planner", type=Path, help="planner-restart report at (8, 5, 4, 2, 1); required for step1")
    parser.add_argument("--design", help=f"step-1 design name in {DESIGNS.name} (step 1's default {DEFAULT_DESIGN}); for step 2, the design whose "
                                         "step-1 reports it checks, under that design's platform rule (without it, one fingerprint)")  # fmt: skip
    parser.add_argument("--probe", type=Path, nargs="*", default=[], help="probe reports, one per workspace, for a design with the probe-set platform rule")
    args = parser.parse_args()
    if args.step == "step1" and args.planner is None:
        parser.error("step1 needs --planner")
    try:
        if args.step == "step1":
            lines, result = step1(_load(args.reports), json.loads(args.planner.read_text(encoding="utf-8")), load_design(args.design or DEFAULT_DESIGN),
                                  _load(args.probe))  # fmt: skip
        else:
            lines, result = step2(_load(args.reports), load_design(args.design) if args.design else None)
    except (KeyError, ValueError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
    print("\n".join(lines))
    print(json.dumps(result))
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
