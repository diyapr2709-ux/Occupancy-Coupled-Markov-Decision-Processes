"""The resolution constant is read from the preregistration's sentence_inconclusive, exactly once."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def _script():
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        import claim_a_resolution
    finally:
        sys.path.remove(str(EXPERIMENTS))
    return claim_a_resolution


@pytest.mark.parametrize("slug", ["2026-11-27-claim-a-boundary-kappa-3", "2026-11-27-claim-a-boundary-delta-3"])
def test_the_constant_is_the_one_both_frozen_files_write(slug):
    text = (ROOT / "preregistrations" / f"{slug}.yaml").read_text(encoding="utf-8")
    assert _script().resolution_constant(text) == 0.707


def test_a_sentence_wrapped_across_lines_is_still_read():
    text = "sentence_inconclusive: >\n  contains 0; the resolution on D was 0.5\n  SD* / Delta_min = r.\n"
    assert _script().resolution_constant(text) == 0.5


@pytest.mark.parametrize("text", ["no sentence here", "the resolution on D was 0.7 SD* / Delta_min = r; the resolution on D was 0.7 SD* / Delta_min = r"])
def test_anything_but_exactly_one_constant_is_refused(text):
    with pytest.raises(ValueError, match="not once"):
        _script().resolution_constant(text)
