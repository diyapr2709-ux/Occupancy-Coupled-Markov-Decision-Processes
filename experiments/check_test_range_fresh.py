"""Whether a candidate test-tier range is untouched by every earlier run, evaluation episode and preregistration.

    .venv/bin/python experiments/check_test_range_fresh.py --first 1300 --last 3299
    .venv/bin/python experiments/check_test_range_fresh.py --first 1700 --last 1739 --eval-first 1300 --eval-last 1339

The first form checks one range as both training seeds and evaluation indices (a whole new tier); the second checks a
test's own training-seed block and evaluation window apart, as each test inside an already-used tier needs.

A seeds.yaml tier gives two kinds of integer: a training seed s inside the tier, and an evaluation episode index i
inside the tier, run on eval_seed(i) = i + EVAL_SEED_OFFSET (ocmdp.eval.seeds). Every launcher evaluates on the
tier's indices from tier.start (train_agent, the planner sweeps, the value-of-coupling drivers) or from a
--first-episode inside the tier (sweep_phase_offset), and refuses more episodes than the tier holds. Moving the test
tier to [first, last] therefore gives later test launches training seeds in that range and evaluation episodes
eval_seed(first + e). The range is fresh when:

  1. no JSON file under runs/ names an integer of [first, last] under a seed key (training seeds), or an integer of
     eval_seed([first, last]) under a seed key (evaluation episodes), or a (first_episode, episodes) pair whose indices
     meet [first, last]; a JSON file that does not parse counts against the range if a number of either range
     appears in its text outside string literals;
  2. no report's (tier, episodes) pair implies an evaluation index in [first, last], using every start the tier has had
     in seeds.yaml's history and working copy except a start inside [first, last] (that version is the change under
     check; a report run under it records its evaluation_episode_seeds, which rule 1 reads);
  3. no preregistration or pending draft names such an integer on a seeds, episode or first_episode line;
  4. the ledger's test lines all belong to preregistrations whose seeds lines lie outside the range.

With --eval-first and --eval-last, every evaluation rule (episode seeds, episode windows, implied indices, episode
declarations) reads that window and every training-seed rule (seed keys, seeds lines, the ledger) reads [first, last].

Paths under the Claim A blindness rule (runs/claim_a/, runs/phase/phase_20261126_*) are not opened; they are covered by
their preregistrations' declared episodes (rule 3) and by the launchers' bound on episodes (the old test tier ended at
1299); that is a structural argument beside the scan, not a scan of those files. This script's own earlier printouts (runs/test_prep/fresh_range_*) name candidate ranges and are skipped.
A key is a seed key when its name ends in "seed" or "seeds" and does not start with a count prefix (SEED_KEY,
COUNT_KEY). Only locations of hits are printed, never any other value. Writes a text and a JSON printout under runs/test_prep/ (new files only).
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_SEED_OFFSET = 10_000  # ocmdp.eval.seeds.EVAL_SEED_OFFSET; checked against the module in main()
BLIND = ("runs/claim_a/", "runs/phase/phase_20261126_")
OWN = "runs/test_prep/fresh_range_"  # this script's own printouts name the candidate range; they are not runs
TIER_LINE = re.compile(r"^(\w+):\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]", re.M)
# a key names seeds when it ends in seed or seeds, optionally followed by _range, _block, _first or _last (seed, seeds,
# eval_seed, evaluation_episode_seeds, seed_range, ...); keys that count seeds (seeds_at_m, seeds_for_power, n_seeds,
# ...) do not end that way or start with a count prefix; a two-integer list under a seed key is also read as an
# inclusive range, which can only add hits
SEED_KEY = re.compile(r"(^|_)seeds?(_range|_block|_first|_last)?$")
COUNT_KEY = re.compile(r"^(n|num|number_of|count)_")
DECLARATION = re.compile(r"^\s*(seeds|first_episode|episode_seeds|evaluation_episodes|test_seeds|seed_block)\s*:\s*(.*)$", re.M)


def integers(value) -> list[int]:
    """Every int inside value (nested lists and dicts included); bools are not integers here."""
    if isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, list):
        return [i for v in value for i in integers(v)]
    if isinstance(value, dict):
        return [i for v in value.values() for i in integers(v)]
    return []


def scan_json(obj, path: str, train: range, indices: range, tiers: dict[str, list[int]], hits: list[dict]) -> None:
    """Append every hit in a parsed JSON object, depth first: training seeds against `train`, evaluation indices and
    their seeds against `indices`."""
    evaluation = range(indices.start + EVAL_SEED_OFFSET, indices.stop + EVAL_SEED_OFFSET)
    if isinstance(obj, list):
        for k, item in enumerate(obj):
            scan_json(item, f"{path}[{k}]", train, indices, tiers, hits)
        return
    if not isinstance(obj, dict):
        return
    first, count = obj.get("first_episode"), obj.get("episodes")
    if isinstance(first, int) and not isinstance(first, bool) and isinstance(count, int) and not isinstance(count, bool):
        if first < indices.stop and indices.start < first + count:
            hits.append({"where": path, "key": "first_episode+episodes", "kind": "evaluation index"})
    tier = obj.get("tier")
    if isinstance(tier, str) and tier in tiers and isinstance(count, int) and not isinstance(count, bool) and first is None:
        # every start this tier has had, except one inside the candidate indices: a seeds.yaml that already starts the
        # tier there is the change under check, and a report run under it records its evaluation_episode_seeds
        for start in (s for s in tiers[tier] if s not in indices):
            if start < indices.stop and indices.start < start + count:
                hits.append({"where": path, "key": "tier+episodes", "kind": "evaluation index implied by the tier"})
    for key, value in obj.items():
        name = str(key).lower()
        if SEED_KEY.search(name) and not COUNT_KEY.search(name):
            found = integers(value)
            if isinstance(value, list) and len(found) == 2 and found[1] > found[0] + 1:
                found = list(range(found[0], found[1] + 1))  # two integers may be an inclusive range's endpoints
            if any(i in train for i in found) and "episode" not in name and "eval" not in name:
                hits.append({"where": f"{path}.{key}", "key": key, "kind": "training seed"})
            if any(i in evaluation for i in found):
                hits.append({"where": f"{path}.{key}", "key": key, "kind": "evaluation episode seed"})
        scan_json(value, f"{path}.{key}", train, indices, tiers, hits)


def tier_history(root: Path) -> tuple[dict[str, list[int]], list[str]]:
    """Every start each tier has had in seeds.yaml, over the file's git history and the working copy."""
    texts = [(root / "seeds.yaml").read_text(encoding="utf-8")]
    log = subprocess.run(["git", "log", "--format=%H", "--", "seeds.yaml"], cwd=root, capture_output=True, text=True)
    commits = log.stdout.split() if log.returncode == 0 else []
    for commit in commits:
        shown = subprocess.run(["git", "show", f"{commit}:seeds.yaml"], cwd=root, capture_output=True, text=True)
        if shown.returncode == 0:
            texts.append(shown.stdout)
    starts: dict[str, set[int]] = {}
    for text in texts:
        for name, lo, _ in TIER_LINE.findall(text):
            starts.setdefault(name, set()).add(int(lo))
    return {name: sorted(s) for name, s in starts.items()}, commits


def declared(text: str, train: range, indices: range) -> list[str]:
    """Lines of a preregistration or draft that declare training seeds in `train`, or evaluation episodes (as indices
    or as evaluation seeds) in `indices`."""
    evaluation = range(indices.start + EVAL_SEED_OFFSET, indices.stop + EVAL_SEED_OFFSET)
    count = re.search(r"^\s*episodes:\s*(\d+)\b", text, re.M)  # a declared first_episode spans this many indices
    out = []
    for match in DECLARATION.finditer(text):
        found = [int(x) for x in re.findall(r"\d+", match.group(2))]
        if match.group(1) == "first_episode" and len(found) == 1:
            # without a readable episodes line the span is unknown: fail closed, reaching to the window's end
            stop = found[0] + int(count.group(1)) if count is not None else max(indices.stop, found[0] + 1)
            found = list(range(found[0], stop))
        seeds_line = match.group(1) in ("seeds", "test_seeds", "seed_block")
        if any((i in train) if seeds_line else (i in indices or i in evaluation) for i in found):
            out.append(match.group(0).strip()[:160])
    return out


def check(root: Path, first: int, last: int, exclude: list[str], eval_first: int | None = None, eval_last: int | None = None) -> dict:
    """Freshness of training seeds [first, last] and evaluation indices [eval_first, eval_last] (by default the same range)."""
    train = range(first, last + 1)
    indices = range(first if eval_first is None else eval_first, (last if eval_last is None else eval_last) + 1)
    evaluation = range(indices.start + EVAL_SEED_OFFSET, indices.stop + EVAL_SEED_OFFSET)
    tiers, commits = tier_history(root)
    current = {name: (int(lo), int(hi)) for name, lo, hi in TIER_LINE.findall((root / "seeds.yaml").read_text(encoding="utf-8"))}
    overlaps = [name for name, (lo, hi) in current.items()
                if name != "test" and any(lo <= r.stop - 1 and r.start <= hi for r in (train, indices))]  # fmt: skip
    hits, unreadable, blind, read = [], [], [], 0
    for path in sorted((root / "runs").rglob("*.json")):
        relative = path.relative_to(root).as_posix()
        if relative.startswith(BLIND):
            blind.append(relative)
            continue
        if relative.startswith(OWN):
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            # a truncated or empty file cannot be parsed; any number of the range outside its string literals (dates and
            # hashes live in strings) counts against it
            raw = re.sub(r'"(?:[^"\\]|\\.)*"?', '""', path.read_bytes().decode("utf-8", errors="replace"))
            near = [int(x) for x in re.findall(r"(?<![\d.])\d+(?![\d.])", raw) if int(x) in train or int(x) in indices or int(x) in evaluation]
            unreadable.append({"file": relative, "error": type(exc).__name__, "bytes": path.stat().st_size, "integers_in_range": len(near)})
            continue
        read += 1
        found: list[dict] = []
        scan_json(obj, "$", train, indices, tiers, found)
        hits.extend({"file": relative, **h} for h in found)
    declarations = []
    for folder in ("preregistrations", "pending"):
        for path in sorted((root / folder).glob("*")):
            relative = path.relative_to(root).as_posix()
            if not path.is_file() or path.suffix not in (".yaml", ".yml", ".md") or relative in exclude:
                continue
            for line in declared(path.read_text(encoding="utf-8"), train, indices):
                declarations.append({"file": relative, "line": line})
    ledger_tests = sorted({line.split("|")[2] for line in (root / "runs" / "ledger.txt").read_text(encoding="utf-8").splitlines()
                           if line.count("|") >= 2 and line.split("|")[1] == "test"})  # fmt: skip
    ledger_hits = []
    for slug in ledger_tests:
        prereg = root / "preregistrations" / f"{slug}.yaml"
        if not prereg.is_file():
            ledger_hits.append({"slug": slug, "problem": "no frozen preregistration of that name"})
            continue
        lines = re.findall(r"^seeds:\s*(.*)$", prereg.read_text(encoding="utf-8"), re.M)
        if any(int(x) in train for line in lines for x in re.findall(r"\d+", line)):
            ledger_hits.append({"slug": slug, "problem": "its seeds line meets the range"})
    fresh = not (overlaps or hits or declarations or ledger_hits or any(u["integers_in_range"] for u in unreadable))
    return {
        "candidate": {"first": first, "last": last, "training_seeds": [first, last],
                      "evaluation_indices": [indices.start, indices.stop - 1],
                      "evaluation_episode_seeds": [evaluation.start, evaluation.stop - 1]},
        "seeds_yaml_now": current, "tier_starts_in_history": tiers, "seeds_yaml_commits": commits,
        "overlaps_other_tiers": overlaps, "json_files_read": read, "json_hits": hits, "unreadable_json": unreadable,
        "blind_paths_not_opened": len(blind), "declarations": declarations, "ledger_test_slugs": ledger_tests,
        "ledger_hits": ledger_hits, "excluded_drafts": exclude, "fresh": fresh,
    }  # fmt: skip


def render(result: dict, script_sha: str) -> str:
    c = result["candidate"]
    lines = [
        "Freshness of a candidate test-tier range (experiments/check_test_range_fresh.py)",
        f"script sha256 {script_sha}",
        f"candidate: training seeds {c['training_seeds']}, evaluation indices {c['evaluation_indices']}, evaluation episode seeds "
        f"{c['evaluation_episode_seeds']} (eval_seed = index + {EVAL_SEED_OFFSET})",
        f"seeds.yaml now: {result['seeds_yaml_now']}; tier starts over its git history ({len(result['seeds_yaml_commits'])} commits): "
        f"{result['tier_starts_in_history']}",
        f"overlap with another current tier: {result['overlaps_other_tiers'] or 'none'}",
        f"JSON files under runs/ read: {result['json_files_read']}; unreadable: {len(result['unreadable_json'])}; "
        f"not opened (Claim A blindness rule): {result['blind_paths_not_opened']}",
        f"hits in runs/: {len(result['json_hits'])}",
    ]  # fmt: skip
    lines += [f"  {h['file']} {h['where']} ({h['kind']})" for h in result["json_hits"][:200]]
    lines += [f"  unreadable: {u['file']} ({u['error']}, {u['bytes']} bytes; numbers of the range outside strings: {u['integers_in_range']})"
              for u in result["unreadable_json"]]
    lines.append(f"declarations in preregistrations/ and pending/ naming the range: {len(result['declarations'])}"
                 + (f" (excluded, being the drafts that reserve it: {', '.join(result['excluded_drafts'])})" if result["excluded_drafts"] else ""))  # fmt: skip
    lines += [f"  {d['file']}: {d['line']}" for d in result["declarations"]]
    lines.append(f"ledger test slugs: {', '.join(result['ledger_test_slugs'])}; problems: {result['ledger_hits'] or 'none'}")
    lines.append(f"FRESH: {'yes' if result['fresh'] else 'no'}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, required=True, help="first training seed (and evaluation index, unless --eval-first)")
    parser.add_argument("--last", type=int, required=True, help="last training seed (and evaluation index, unless --eval-last)")
    parser.add_argument("--eval-first", type=int, help="first evaluation index, when the evaluation window is checked apart from the seeds")
    parser.add_argument("--eval-last", type=int, help="last evaluation index")
    parser.add_argument("--exclude", nargs="*", default=[], help="draft files (repository-relative) that reserve the range and are not counted")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "test_prep")
    args = parser.parse_args()
    if not 0 <= args.first <= args.last:
        parser.error("--first and --last must satisfy 0 <= first <= last")
    if (args.eval_first is None) != (args.eval_last is None) or (args.eval_first is not None and not 0 <= args.eval_first <= args.eval_last):
        parser.error("--eval-first and --eval-last go together and must satisfy 0 <= eval-first <= eval-last")
    sys.path.insert(0, str(ROOT))
    from ocmdp.eval.seeds import EVAL_SEED_OFFSET as module_offset

    if module_offset != EVAL_SEED_OFFSET:
        parser.error(f"ocmdp.eval.seeds.EVAL_SEED_OFFSET is {module_offset}, this script assumes {EVAL_SEED_OFFSET}")
    result = check(ROOT, args.first, args.last, args.exclude, args.eval_first, args.eval_last)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    text = render(result, script_sha)
    args.out.mkdir(parents=True, exist_ok=True)
    window = "" if args.eval_first is None else f"_eval_{args.eval_first}_{args.eval_last}"
    stem = f"fresh_range_{args.first}_{args.last}{window}_{time.strftime('%Y%m%d_%H%M%S')}"
    for suffix, body in ((".txt", text), (".json", json.dumps({"script_sha256": script_sha, **result}, indent=2))):
        target = args.out / f"{stem}{suffix}"
        with open(target, "x", encoding="utf-8", newline="\n") as handle:  # new files only
            handle.write(body)
    print(text, end="")
    return 0 if result["fresh"] else 1


if __name__ == "__main__":
    sys.exit(main())
