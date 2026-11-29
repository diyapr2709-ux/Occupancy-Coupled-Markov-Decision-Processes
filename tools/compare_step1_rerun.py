"""Apply the step-1 rerun rule (decisions/2026-11-29.md) to one rerun report against its original and the probe.

    python tools/compare_step1_rerun.py <original report> <rerun report> <probe report>

A rerun replaces its original only if (i) every rerun job's platform fingerprint lies in the probe's
set, (ii) for every seed and agent the initial, first-window and final parameter hashes equal the
original's, or both runs diverged at the same decision with the same message, and (iii) each run's
record equals the original's apart from where and how long it ran. Prints pass or fail and the names
of differing keys only, never a value, so no outcome is read.
"""

import hashlib
import json
import sys

VOLATILE = {"host", "seconds", "fingerprint_matches_launch"}  # where and how long a job ran, not what it computed


def comparable(run: dict) -> dict:
    """What a run computed. A checkpoint's path embeds its report's own name and is a location; its sha256 and size are kept."""
    out = {k: v for k, v in run.items() if k not in VOLATILE}
    out["checkpoints"] = [{k: v for k, v in c.items() if k != "path"} for c in run.get("checkpoints", [])]
    return out


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def same_weights(a: dict, b: dict) -> bool:
    if "diverged" in a or "diverged" in b:
        return (a.get("diverged"), a.get("diverged_at_decision")) == (b.get("diverged"), b.get("diverged_at_decision"))
    return a["parameter_sha256"] == b["parameter_sha256"]


def main() -> int:
    orig, rerun, probe = (json.load(open(path, encoding="utf-8")) for path in sys.argv[1:4])
    probe_fps = {r["host"]["fingerprint"]["platform_fingerprint"] for r in probe["runs"]}
    original = {(r["seed"], r["variant"]): r for r in orig["runs"]}
    repeated = {(r["seed"], r["variant"]): r for r in rerun["runs"]}
    ok = set(original) == set(repeated)
    if not ok:
        print("the two reports hold different (seed, variant) sets")
    outside = sum(r["host"]["fingerprint"]["platform_fingerprint"] not in probe_fps for r in rerun["runs"])
    print(f"(i) rerun jobs outside the probe set: {outside}")
    ok &= outside == 0
    weight_bad = record_bad = 0
    differing: set[str] = set()
    for key in sorted(set(original) & set(repeated)):
        a, b = comparable(original[key]), comparable(repeated[key])
        weight_bad += not same_weights(original[key], repeated[key])
        if hashlib.sha256(canonical(a).encode()).digest() != hashlib.sha256(canonical(b).encode()).digest():
            record_bad += 1
            differing |= {k for k in set(a) | set(b) if canonical(a.get(k)) != canonical(b.get(k))}
    print(f"(ii) runs whose weight hashes or divergence differ: {weight_bad} of {len(original)}")
    print(f"(iii) runs whose record differs: {record_bad}; differing keys: {sorted(differing)}")
    ok &= weight_bad == 0 and record_bad == 0
    print("RERUN REPLACES ORIGINAL" if ok else "RULE FAILS: DEFECT STANDS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
