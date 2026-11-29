"""The 2026-11-30b design and its probe-set-arithmetic platform rule in steps 1 and 2, on synthetic reports with fingerprints hashed as train_agent records them."""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from test_checker_fixes import _step2_report
from test_step1_designs import PLANNER, _design_set

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
FIELDS = {  # every field train_agent.platform_fields records, with the values of one CPU
    "python": "3.11.9", "python_implementation": "CPython", "cpu": "model A", "numpy_cpu_features": ["AVX2", "FMA3", "SSE42"],
    "simd": "AVX2", "torch": "2.5.1", "torch_git": "a" * 40, "torch_cuda": None, "torch_config_sha256": "b" * 64,
    "deterministic_algorithms": False, "torch_threads": 1, "torch_interop_threads": 1, "numpy": "2.1.3", "numpy_config_sha256": "c" * 64,
    "gymnasium": "1.0.0", "distributions_sha256": "d" * 64, "environment": {"OMP_NUM_THREADS": "1", "MKL_CBWR": None, "PYTHONHASHSEED": "0"},
    "arithmetic_canary": {"size": "full", "decisions": 2000, "sha256": "e" * 64},
}  # fmt: skip
WORKSPACE = {"A" * 64: FIELDS, "B" * 64: {**FIELDS, "cpu": "model B"}}  # the fixture's placeholder fingerprints of modal-a and modal-b
OTHER = "f" * 64  # a distributions_sha256 the probes did not record
NOT_A_PROBE = 1  # c-given fixed 0 at 24 000 decisions on modal-a; the probes are fixed 0.3 and 1 at 12 000


@pytest.fixture
def protocol():
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        import check_dev_protocol
    finally:
        sys.path.remove(str(EXPERIMENTS))
    return check_dev_protocol


def _stored(fields: dict, platform: str = "Linux-6.1-x86_64", hashed: dict | None = None) -> dict:
    """A job's fingerprint as a report stores it: train_agent.platform_fields hashes `hashed` (default `fields`) as sorted JSON."""
    digest = hashlib.sha256(json.dumps(hashed or fields, sort_keys=True).encode()).hexdigest()
    return {"platform": platform, **copy.deepcopy(fields), "platform_fingerprint": digest}


def _realistic(protocol, name: str):
    """design `name`'s synthetic reports and probes, every job's placeholder fingerprint replaced by its workspace's recorded fields."""
    _, reports, probes = _design_set(protocol)
    for report in reports:
        for run in report["runs"]:
            run["host"]["fingerprint"] = _stored(WORKSPACE[run["host"]["fingerprint"]["platform_fingerprint"]])
    return protocol.load_design(name), reports, probes


def _move(report: dict, seed: int, fingerprint: dict) -> None:
    """Give both runs of one seed, a pair that trains in one process, the fingerprint `fingerprint`."""
    for run in report["runs"]:
        if run["seed"] == seed:
            run["host"]["fingerprint"] = copy.deepcopy(fingerprint)


def test_the_table_holds_2026_11_30b_as_2026_11_30_with_the_arithmetic_platform_rule(protocol):
    original, amended = protocol.load_design("2026-11-30"), protocol.load_design("2026-11-30b")
    assert original["platform_rule"] == "probe-set" and amended["platform_rule"] == "probe-set-arithmetic"
    changed = {"name", "fixed", "platform_rule", "disclosures"}
    assert set(original) == set(amended) and {k: v for k, v in original.items() if k not in changed} == {k: v for k, v in amended.items() if k not in changed}
    kept = len(original["disclosures"])
    assert amended["disclosures"][:kept] == original["disclosures"] and len(amended["disclosures"]) > kept  # disclosures are only added
    added = " ".join(amended["disclosures"][kept:])
    assert "2026-11-29" in added and "before any convergence outcome" in added and "22 run records" in added and "10 of the 76 reports" in added
    assert "2026-11-29" in amended["fixed"] and amended["fixed"] != original["fixed"]


def test_the_recorded_fields_reproduce_the_fingerprint_train_agent_records(protocol, monkeypatch):
    train_agent = sys.modules["train_agent"]  # the module check_dev_protocol imported
    monkeypatch.setenv(train_agent.CANARY_ENV, "tiny")
    monkeypatch.setattr(train_agent, "_per_process", {})
    stored = json.loads(json.dumps(train_agent.platform_fields()))  # a job's fingerprint as its report stores it
    fields = protocol._arithmetic_fields(stored)
    assert fields is not None and set(fields) == set(stored) - {"platform", "platform_fingerprint", "distributions_sha256"}
    assert protocol._arithmetic_fields({**stored, "platform": "another description"}) == fields  # platform is not hashed
    assert protocol._arithmetic_fields({**stored, "distributions_sha256": OTHER}) is None  # an edited field no longer reproduces the hash
    assert protocol._arithmetic_fields({k: v for k, v in stored.items() if k != "simd"}) is None  # nor does a field left out


def test_a_job_differing_from_the_probe_in_distributions_alone_counts_inside_and_is_noted(protocol):
    design, reports, probes = _realistic(protocol, "2026-11-30b")
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "CONVERGED" and "note probe-set-arithmetic: 0 job(s) in 0 report(s) counted inside, differing from a probe job in platform and distributions_sha256 alone" in lines, lines
    design, reports, probes = _realistic(protocol, "2026-11-30b")
    _move(reports[NOT_A_PROBE], 7, _stored({**FIELDS, "distributions_sha256": OTHER}, platform="Linux-6.2-x86_64"))
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "CONVERGED" and result["design"] == "2026-11-30b", lines
    name = reports[NOT_A_PROBE]["_path"]
    assert f"note {name}: 2 job(s) outside the probe set of modal-a equal a probe job in every recorded fingerprint field but platform and distributions_sha256, " \
           "counted inside by the probe-set-arithmetic rule: oc-sac seed 7, sac seed 7" in lines  # fmt: skip
    assert "note probe-set-arithmetic: 2 job(s) in 1 report(s) counted inside, differing from a probe job in platform and distributions_sha256 alone" in lines
    assert any(line.startswith("note (b) c-given fixed 0 [8, 5, 4, 2, 1]") and "seed 7: lengths ran on 2 fingerprints" in line for line in lines)  # grouping unchanged


@pytest.mark.parametrize("change", [
    {"arithmetic_canary": {"size": "full", "decisions": 2000, "sha256": "9" * 64}},
    {"cpu": "model C"},
    {"simd": "AVX512"},
    {"environment": {"OMP_NUM_THREADS": "4", "MKL_CBWR": None, "PYTHONHASHSEED": "0"}},
], ids=["canary", "cpu", "simd", "environment"])  # fmt: skip
@pytest.mark.parametrize("distributions", [FIELDS["distributions_sha256"], OTHER], ids=["same-distributions", "other-distributions"])
def test_a_job_differing_in_any_other_field_is_still_a_defect(protocol, change, distributions):
    design, reports, probes = _realistic(protocol, "2026-11-30b")
    _move(reports[NOT_A_PROBE], 7, _stored({**FIELDS, **change, "distributions_sha256": distributions}))
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "DEFECT" and result["defects"] == [f"{reports[NOT_A_PROBE]['_path']}: 1 job fingerprint(s) outside the probe set of modal-a"], lines
    assert "note probe-set-arithmetic: 0 job(s) in 0 report(s) counted inside, differing from a probe job in platform and distributions_sha256 alone" in lines


def test_the_fields_must_be_the_whole_record_and_come_from_the_jobs_own_workspace(protocol):
    design, reports, probes = _realistic(protocol, "2026-11-30b")
    hidden = _stored({**FIELDS, "distributions_sha256": OTHER}, hashed={**FIELDS, "distributions_sha256": OTHER, "cpu": "model C"})
    _move(reports[NOT_A_PROBE], 7, hidden)  # the recorded fields match the probe's, but the hash covers a CPU they do not record
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "DEFECT" and any("outside the probe set of modal-a" in d for d in result["defects"]), lines
    design, reports, probes = _realistic(protocol, "2026-11-30b")
    _move(reports[NOT_A_PROBE], 7, _stored({**WORKSPACE["B" * 64], "distributions_sha256": OTHER}))  # modal-b's CPU on a modal-a report
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "DEFECT" and any("outside the probe set of modal-a" in d for d in result["defects"]), lines


def test_the_probe_set_rule_is_unchanged(protocol):
    design, reports, probes = _realistic(protocol, "2026-11-30")
    _move(reports[NOT_A_PROBE], 7, _stored({**FIELDS, "distributions_sha256": OTHER}))
    lines, result = protocol.step1(reports, PLANNER, design, probes)
    assert result["verdict"] == "DEFECT" and result["defects"] == [f"{reports[NOT_A_PROBE]['_path']}: 1 job fingerprint(s) outside the probe set of modal-a"]
    assert not any("probe-set-arithmetic" in line for line in lines)
    design, reports, probes = _realistic(protocol, "2026-11-30")
    plain, plain_result = protocol.step1(reports, PLANNER, design, probes)
    design, reports, probes = _realistic(protocol, "2026-11-30b")
    amended, amended_result = protocol.step1(reports, PLANNER, design, probes)
    assert [line for line in amended if not line.startswith("note probe-set-arithmetic:")] == plain  # with no job outside the probe set, line for line
    assert {k: v for k, v in amended_result.items() if k != "design"} == {k: v for k, v in plain_result.items() if k != "design"}


# --- step 2 on the step-1 reports at L* -----------------------------------------------------------------------------------------


STEP2_SIZES = (8, 5, 4, 2, 1)


def _step2_set(fields: dict = FIELDS) -> list[dict]:
    """Three step-2 reports of design 2026-11-30's cells at 24 000 decisions, each job and launch on the fingerprint of `fields`."""
    reports = [_step2_report([alpha] * 4, alpha, sizes=STEP2_SIZES, fixed=alpha, quarters=24_000) for alpha in (0.1, 0.3)]
    reports.append(_step2_report([0.2, 0.15, 0.12, 0.11], 0.11, sizes=STEP2_SIZES, quarters=24_000))
    for report in reports:
        for run in report["runs"]:
            run["host"] = {"fingerprint": _stored(fields)}
        report["platform_fingerprint"] = _stored(fields)["platform_fingerprint"]
    return reports


def test_step2_under_2026_11_30b_counts_jobs_differing_in_distributions_alone_as_one_platform_and_notes_them(protocol):
    design = protocol.load_design("2026-11-30b")
    lines, result = protocol.step2(_step2_set(), design)
    assert not result["failed"] and result["design"] == "2026-11-30b", lines
    assert "note probe-set-arithmetic: 0 job(s) in 0 report(s) counted as one platform with the most common job fingerprint, " \
           "differing from it in platform and distributions_sha256 alone (6 jobs on 1 fingerprint(s))" in lines  # fmt: skip
    reports = _step2_set()
    _move(reports[2], 0, _stored({**FIELDS, "distributions_sha256": OTHER}, platform="Linux-6.2-x86_64"))
    lines, result = protocol.step2(reports, design)
    assert not result["failed"], lines
    assert f"note {reports[2]['_path']}: 2 job(s) off the most common job fingerprint equal it in every recorded fingerprint field but platform and " \
           "distributions_sha256, counted as one platform by the probe-set-arithmetic rule: oc-sac seed 0, sac seed 0" in lines  # fmt: skip
    assert "note probe-set-arithmetic: 2 job(s) in 1 report(s) counted as one platform with the most common job fingerprint, " \
           "differing from it in platform and distributions_sha256 alone (6 jobs on 2 fingerprint(s))" in lines  # fmt: skip
    reports[2]["platform_fingerprint"] = reports[2]["runs"][0]["host"]["fingerprint"]["platform_fingerprint"]  # a launch on the admitted fingerprint
    assert not protocol.step2(reports, design)[1]["failed"]


@pytest.mark.parametrize("change", [
    {"arithmetic_canary": {"size": "full", "decisions": 2000, "sha256": "9" * 64}},
    {"cpu": "model C"},
    {"simd": "AVX512"},
    {"environment": {"OMP_NUM_THREADS": "4", "MKL_CBWR": None, "PYTHONHASHSEED": "0"}},
], ids=["canary", "cpu", "simd", "environment"])  # fmt: skip
@pytest.mark.parametrize("distributions", [FIELDS["distributions_sha256"], OTHER], ids=["same-distributions", "other-distributions"])
def test_step2_under_2026_11_30b_still_fails_any_other_difference(protocol, change, distributions):
    reports = _step2_set()
    _move(reports[2], 0, _stored({**FIELDS, **change, "distributions_sha256": distributions}))
    lines, result = protocol.step2(reports, protocol.load_design("2026-11-30b"))
    assert result["failed"] and "platform: by the probe-set-arithmetic rule the jobs fall into 2 platform(s) by their recorded fields, and 0 job(s) " \
           "record fields that do not reproduce their fingerprint; not one platform -> FAIL" in lines  # fmt: skip
    assert [line for line in lines if line.startswith("note")] == [LAUNCHES.format(distinct=1, recorded=3)]  # no job is admitted


def test_step2_under_2026_11_30b_needs_fields_that_reproduce_each_jobs_fingerprint(protocol):
    reports = _step2_set()
    hidden = _stored({**FIELDS, "distributions_sha256": OTHER}, hashed={**FIELDS, "distributions_sha256": OTHER, "cpu": "model C"})
    _move(reports[2], 0, hidden)  # the recorded fields match the others', but the hash covers a CPU they do not record
    lines, result = protocol.step2(reports, protocol.load_design("2026-11-30b"))
    assert result["failed"] and any("2 job(s) record fields that do not reproduce their fingerprint" in line and line.endswith("-> FAIL") for line in lines), lines


LAUNCHES = "note probe-set-arithmetic: {distinct} launch-driver fingerprint(s) recorded by {recorded} of 3 report(s), not compared, " \
           "as step 1's probe-set rules compare job fingerprints alone"  # fmt: skip


def test_step2_under_2026_11_30b_notes_the_launch_driver_fingerprints_and_compares_none_as_step_1_does(protocol):
    design = protocol.load_design("2026-11-30b")
    reports = _step2_set()
    reports[1]["platform_fingerprint"] = _stored({**FIELDS, "distributions_sha256": OTHER})["platform_fingerprint"]  # a launch no job shares
    reports[2]["platform_fingerprint"] = _stored({**FIELDS, "cpu": "model C", "simd": "AVX512"})["platform_fingerprint"]  # a driver on another CPU
    lines, result = protocol.step2(reports, design)
    assert not result["failed"] and LAUNCHES.format(distinct=3, recorded=3) in lines, lines
    del reports[0]["platform_fingerprint"]
    lines, result = protocol.step2(reports, design)
    assert not result["failed"] and LAUNCHES.format(distinct=2, recorded=2) in lines, lines
    _move(reports[2], 0, _stored({**FIELDS, "cpu": "model C"}))  # the job-level rule is unchanged
    lines, result = protocol.step2(reports, design)
    assert result["failed"] and any(line.startswith("platform: by the probe-set-arithmetic rule the jobs fall into 2 platform(s)") for line in lines)
    assert LAUNCHES.format(distinct=2, recorded=2) in lines
    reports = _step2_set()
    reports[1]["platform_fingerprint"] = _stored({**FIELDS, "distributions_sha256": OTHER})["platform_fingerprint"]
    for other in (None, protocol.load_design("2026-11-30")):  # every other design still compares the launches with the jobs
        lines, result = protocol.step2(reports, other)
        assert result["failed"] and "platform: the reports and jobs carry 2 platform fingerprints, not one -> FAIL" in lines
        assert not any("launch-driver" in line for line in lines)


@pytest.mark.parametrize("change, where", [
    ({"sizes": (2, 2)}, "on [2, 2] at 24000"),
    ({"quarters": 6_000}, "at 6000 decisions"),
    ({"fixed": 0.05}, "c-given fixed 0.05"),
], ids=["instance", "length", "configuration"])  # fmt: skip
def test_step2_under_a_design_refuses_reports_outside_it(protocol, change, where):
    reports = _step2_set()
    settings = {"sizes": STEP2_SIZES, "fixed": 0.1, "quarters": 24_000, **change}
    reports[0] = _step2_report([settings["fixed"]] * 4, settings["fixed"], **settings)
    for design in ("2026-11-30b", "2026-11-30"):
        with pytest.raises(ValueError, match=f"is not a report of design {design}") as refused:
            protocol.step2(reports, protocol.load_design(design))
        assert where in str(refused.value)


def test_step2_is_unchanged_without_a_design_and_under_another_platform_rule(protocol):
    reports = _step2_set()
    _move(reports[2], 0, _stored({**FIELDS, "distributions_sha256": OTHER}))
    for design in (None, protocol.load_design("2026-11-30")):
        lines, result = protocol.step2(reports, design)
        assert result["failed"] and "platform: the reports and jobs carry 2 platform fingerprints, not one -> FAIL" in lines
        assert not any("probe-set-arithmetic" in line for line in lines)
    plain, plain_result = protocol.step2(_step2_set())
    amended, amended_result = protocol.step2(_step2_set(), protocol.load_design("2026-11-30b"))
    assert [line for line in amended if not line.startswith("note probe-set-arithmetic:")] == plain  # with one fingerprint, line for line
    assert plain_result["design"] is None and {k: v for k, v in amended_result.items() if k != "design"} == {k: v for k, v in plain_result.items() if k != "design"}


def test_step2_learns_the_design_from_its_command_line(tmp_path):
    reports = _step2_set()
    _move(reports[2], 0, _stored({**FIELDS, "distributions_sha256": OTHER}))
    paths = []
    for i, report in enumerate(reports):
        paths.append(tmp_path / f"train_{i}.json")
        paths[-1].write_text(json.dumps({k: v for k, v in report.items() if k != "_path"}), encoding="utf-8")

    def check(*design):
        done = subprocess.run([sys.executable, str(EXPERIMENTS / "check_dev_protocol.py"), "step2", *design, *map(str, paths)], cwd=ROOT,
                              env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)  # fmt: skip
        return done.returncode, json.loads(done.stdout.strip().splitlines()[-1])

    code, result = check("--design", "2026-11-30b")
    assert code == 0 and result["design"] == "2026-11-30b" and not result["failed"]
    code, result = check()
    assert code == 1 and result["design"] is None and result["failed"]
