"""experiments/train_agent.py's installed-package list: repeated scans that ride out one faulty read, and the list commit c6cd08c read."""

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
BEFORE = ROOT.parent / f"{ROOT.name}-c6cd08c"  # a git worktree of the commit step 1 trained at
BEFORE_COMMIT = "c6cd08c759470cf08805bfe85e2b84aa5c294e43"


@pytest.fixture
def script():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import train_agent
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    return train_agent


def _with_faults(monkeypatch, faulty_scans: set[int]) -> list[int]:
    """Make importlib.metadata.distributions blank one package's metadata, as a failed read does, on the scans numbered in `faulty_scans`."""
    real, scans = importlib.metadata.distributions, []

    def distributions(**kwargs):
        scans.append(len(scans))
        found = list(real(**kwargs))
        if scans[-1] in faulty_scans:
            found[scans[-1] % len(found)] = SimpleNamespace(metadata={"Name": None}, version=None)
        return found

    monkeypatch.setattr(importlib.metadata, "distributions", distributions)
    return scans


def test_one_faulty_scan_is_outvoted_and_the_list_is_the_correct_read(script, monkeypatch):
    correct = script.installed_distributions()
    assert correct and not any(entry.startswith("None==") for entry in correct)
    scans = _with_faults(monkeypatch, {0})
    assert script.installed_distributions() == correct
    assert len(scans) == 3  # the faulty scan, then two that agree
    scans = _with_faults(monkeypatch, {1})
    assert script.installed_distributions() == correct and len(scans) == 4  # a fault between two correct scans needs a fourth


def test_one_faulty_scan_leaves_the_platform_fingerprint_unchanged(script, monkeypatch):
    monkeypatch.setenv(script.CANARY_ENV, "tiny")
    monkeypatch.setattr(script, "_per_process", {})
    clean = script.platform_fields()
    script._per_process.pop(("platform", os.getpid()))  # recompute the fields; the canary stays computed
    scans = _with_faults(monkeypatch, {0})
    faulted = script.platform_fields()
    assert len(scans) == 3
    assert faulted["distributions_sha256"] == clean["distributions_sha256"] == script._sha256_text("\n".join(script.installed_distributions()))
    assert faulted["platform_fingerprint"] == clean["platform_fingerprint"]


def test_scans_that_never_agree_stop_with_a_clear_error(script, monkeypatch):
    scans = _with_faults(monkeypatch, set(range(0, script.DISTRIBUTION_SCANS, 2)))  # faulty, correct, faulty, ...: never two equal in a row
    with pytest.raises(RuntimeError, match=f"differed between every two consecutive scans of {script.DISTRIBUTION_SCANS}"):
        script.installed_distributions()
    assert len(scans) == script.DISTRIBUTION_SCANS


def _is_worktree_of_the_commit(path: Path) -> bool:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True)
    return head.returncode == 0 and head.stdout.strip() == BEFORE_COMMIT and (path / "experiments" / "train_agent.py").is_file()


@pytest.mark.skipif(not (BEFORE.is_dir() and _is_worktree_of_the_commit(BEFORE)), reason=f"no worktree of {BEFORE_COMMIT[:7]} at {BEFORE}")
def test_a_correct_read_gives_the_list_the_commit_before_gave():
    """Each tree's own installed_distributions in its own process, in this environment: the same list, so the same distributions_sha256."""
    snippet = ("import json, sys; sys.path.insert(0, 'experiments'); import train_agent; "
               "print(json.dumps({'file': train_agent.__file__, 'list': train_agent.installed_distributions()}))")
    lists = {}
    for tree in (BEFORE, ROOT):
        env = {**os.environ, "PYTHONPATH": str(tree), "PYTHONDONTWRITEBYTECODE": "1"}
        done = subprocess.run([sys.executable, "-c", snippet], cwd=tree, env=env, capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stderr
        read = json.loads(done.stdout.strip().splitlines()[-1])
        assert Path(read["file"]).resolve().is_relative_to(tree.resolve()), f"train_agent imported from {read['file']}, not {tree}"
        lists[tree] = read["list"]
    assert lists[ROOT] and lists[ROOT] == lists[BEFORE]
