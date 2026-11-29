#!/usr/bin/env bash
# Line B after the owner's choice on step 1's DEFECT (decisions/2026-11-29.md, "The 96 000 reports land"). Option (A)
# is design 2026-11-30b, platform rule probe-set-arithmetic (experiments/step1_designs.json), and has the three steps
# below. Option (B), keeping design 2026-11-30, has none: line B stops at step 1. Each step refuses unless its
# preconditions hold, and nothing under runs/ is rewritten.
#
#   bash tools/after_step1_decision.sh check-a                    # on this machine, in the main checkout
#   bash tools/after_step1_decision.sh val-clone                  # prints the commands that put HEAD in a new cluster clone
#   bash tools/after_step1_decision.sh val-submit PLATFORM HOURS  # prints the val submit command and the ledger step
#
# check-a refuses unless HEAD is a commit with clean code (ocmdp/, experiments/, tools/, pyproject.toml, seeds.yaml)
# whose design table holds 2026-11-30b, equal to 2026-11-30 in everything but its platform rule and its record of when
# and why it was fixed, and whose checker implements that rule in step 1 and step 2. It writes
# LAUNCH/slurm-reports-final.txt: the 76 original reports of slurm-reports.txt, one per configuration and length, the
# set 2026-11-30's check read. Design 2026-11-30b checks that original set, so no rerun replaces any. It then runs step
# 1 under 2026-11-30b on those
# reports, with the cluster probe and the planner reference step 1 was checked with, to STEP1_OUT, and, only if step 1
# printed CONVERGED, step 2 on the 19 reports at L* under 2026-11-30b (--design, so its platform rule is the same
# arithmetic rule) to STEP2_OUT. Each printout is written once: the step refuses if its file exists, and when the
# checker refuses its inputs (no result line) nothing is written.
#
# val-clone and val-submit: the val package (experiments/val_selection.py, tools/launch_val_selection.sh,
# experiments/score_line_b.py) runs from a new clone at HEAD beside the step-1 clone, never from the step-1 clone,
# which stays at step 1's commit. Both refuse unless check-a's printouts are a CONVERGED step 1 under 2026-11-30b and
# a step 2 under 2026-11-30b that passed without widening on the 19 configurations at L*, judged by val_selection.py's
# own functions as the launcher judges them, and unless HEAD meets the launcher's code rule (its training library
# equals step 1's commit, and under experiments/ only its CHANGEABLE files differ), read from the launcher so the two
# cannot disagree.
# They print commands and run none of them.
#
# Values that name a host, an allocation or a cluster directory stay out of this file and come from the operator:
#   OCMDP_CLUSTER_HOST      ssh destination of the cluster's login node
#   OCMDP_STEP1_CLONE       absolute cluster path of the clone step 1's cluster reports ran from
#   OCMDP_VENV              absolute cluster path of the virtual environment that ran them
#   OCMDP_STAGE_DIR         absolute local directory, outside this checkout, for the copy sent to the cluster (default TMPDIR)
#   OCMDP_SLURM_ACCOUNT, OCMDP_SLURM_CONSTRAINT and, if set, OCMDP_SLURM_PARTITION   (val-submit)
# val-submit derives the rest: OCMDP_LOCK is HEAD, the verdict files are the copies val-clone sends, and
# OCMDP_LEDGER_TODAY is the count of lines dated today in this checkout's runs/ledger.txt, the only ledger.
set -euo pipefail
set -o noclobber  # nothing under runs/ is rewritten
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=.venv/bin/python
DESIGN=2026-11-30b
ORIGINAL=2026-11-30
LAUNCH=runs/train/launches/step1_2026_11_30
REPORTS=$LAUNCH/slurm-reports.txt  # every step-1 report copied back, as "<cell>-<length> <path>", reruns as "<cell>-<length>-rerun"
FINAL=$LAUNCH/slurm-reports-final.txt
DEFECT_PRINTOUT=runs/dev_protocol/step1_2026_11_30_check.txt  # 2026-11-30's check, which read the 76 original reports
PLANNER=runs/planner/planner_20261128_202007_583.json  # the planner reference of step 1's commit
PROBE=f0-24000  # the cluster probe: its jobs' fingerprints are the hpc-a probe set (decisions/2026-11-29.md)
STEP1_OUT=runs/dev_protocol/step1_2026_11_30b_check.txt
STEP2_OUT=runs/dev_protocol/step2_2026_11_30b_check.txt
CODE=(ocmdp experiments tools pyproject.toml seeds.yaml)
LAUNCHER=tools/launch_val_selection.sh
SAFE='^/[A-Za-z0-9._/-]*[A-Za-z0-9._-]$'  # an absolute path that a printed command can hold unquoted

usage() { echo "usage: $0 check-a | val-clone | val-submit PLATFORM HOURS" >&2; exit 64; }
refuse() { echo "refused: $*" >&2; exit 2; }

require_python() { [ -x "$PY" ] || refuse "no virtual environment at $ROOT/$PY"; }

require_clean_head() {  # a printout or a clone names the commit it came from only if the code is that commit's
  git rev-parse --verify -q 'HEAD^{commit}' >/dev/null || refuse "HEAD is not a commit"
  if ! git diff --quiet HEAD -- "${CODE[@]}" || [ -n "$(git ls-files --others --exclude-standard -- "${CODE[@]}")" ]; then
    refuse "uncommitted or untracked code under ${CODE[*]}; HEAD must be the owner's commit with clean code"
  fi
}

require_design() {  # HEAD's table holds 2026-11-30b as prepared, and HEAD's checker implements its rule
  PYTHONPATH="$ROOT:$ROOT/experiments" "$PY" - "$ORIGINAL" "$DESIGN" <<'EOF' || exit 2
import inspect
import sys

import check_dev_protocol as protocol

try:
    original, amended = (protocol.load_design(name) for name in sys.argv[1:3])
except ValueError as exc:
    sys.exit(f"refused: {exc}")
if amended["platform_rule"] != "probe-set-arithmetic":
    sys.exit(f"refused: design {sys.argv[2]} has platform rule {amended['platform_rule']!r}, not 'probe-set-arithmetic'")
recorded = {"name", "fixed", "disclosures", "platform_rule"}  # what the amendment changes: its name, when and why, and the rule
differ = sorted(k for k in set(original) | set(amended) if k not in recorded and original.get(k) != amended.get(k))
if differ:
    sys.exit(f"refused: design {sys.argv[2]} differs from {sys.argv[1]} in {differ}, beyond its platform rule")
if getattr(protocol, "ARITHMETIC_IGNORED", None) != ("platform", "distributions_sha256"):
    sys.exit("refused: the checker at HEAD does not implement the probe-set-arithmetic rule as prepared")
if "design" not in inspect.signature(protocol.step2).parameters:  # else step 2 would ignore --design and its printout be the one-fingerprint check's
    sys.exit("refused: the checker's step 2 at HEAD takes no design, so it cannot apply the probe-set-arithmetic rule")
EOF
}

final_list() {  # REPORTS' 76 originals in its order, once they are the design's reports and the set 2026-11-30's check read
  PYTHONPATH="$ROOT:$ROOT/experiments" "$PY" - "$DESIGN" "$ORIGINAL" "$REPORTS" "$DEFECT_PRINTOUT" <<'EOF'
import json
import re
import sys
from pathlib import Path

import check_dev_protocol as protocol

design_name, original_name, listing, printout = sys.argv[1:5]


def cell_id(cell: dict) -> str:
    """A configuration's name as the step-1 launchers write it (tools/launch_step1_slurm.sh, tools/launch_val_selection.sh)."""
    name = f"f{cell['alpha']:g}" if cell["temperature"] == "fixed" else f"c{cell['target_fraction']:g}"
    name += "d" if cell.get("critic_entropy", 1.0) != 1.0 else ""
    return ("n" if cell["condition"] == "no-c" else "") + name


design = protocol.load_design(design_name)
expected = {f"{cell_id(cell)}-{length}" for cell in design["cells"] for length in design["lengths"]}
originals, reruns = [], []
for number, line in enumerate(Path(listing).read_text(encoding="utf-8").splitlines(), 1):
    fields = line.split()
    if len(fields) != 2 or not re.fullmatch(r"runs/train/train_[0-9_]+\.json", fields[1]):
        sys.exit(f"refused: {listing}:{number} is not '<name> runs/train/train_<id>.json': {line!r}")
    (reruns if fields[0].endswith("-rerun") else originals).append(tuple(fields))
names = [name for name, _ in originals]
paths = [path for _, path in originals]
problems = []
if sorted(set(expected) - set(names)):
    problems.append(f"no original report for {sorted(set(expected) - set(names))}")
if sorted(set(names) - expected):
    problems.append(f"names outside design {design_name}: {sorted(set(names) - expected)}")
if sorted({name for name in names if names.count(name) > 1}):
    problems.append(f"listed more than once: {sorted({name for name in names if names.count(name) > 1})}")
if [name for name, _ in reruns if name.removesuffix("-rerun") not in expected]:
    problems.append(f"reruns of no design report: {[name for name, _ in reruns if name.removesuffix('-rerun') not in expected]}")
if len(set(paths)) != len(paths) or set(paths) & {path for _, path in reruns}:
    problems.append("one report file is listed under two names")
if [path for path in paths if not Path(path).is_file()]:
    problems.append(f"missing report files: {[path for path in paths if not Path(path).is_file()]}")
if problems:
    sys.exit(f"refused: {listing}: " + "; ".join(problems))
# 2026-11-30's check notes every report it read by file name, and its result line ends the printout
lines = [line for line in Path(printout).read_text(encoding="utf-8").splitlines() if line.strip()]
read = sorted(m.group(1) for line in lines if (m := re.match(r"note (train_[0-9_]+\.json): [0-9]+ fingerprint\(s\) on ", line)))
result = json.loads(lines[-1])
if result.get("verdict") != "DEFECT" or result.get("design") != original_name:
    sys.exit(f"refused: {printout} does not end with design {original_name}'s DEFECT")
if read != sorted(Path(path).name for path in paths):
    sys.exit(f"refused: the original reports of {listing} are not the set {printout} read")
print("\n".join(f"{name} {path}" for name, path in originals))
EOF
}

result_of() {  # printout, keys: those keys of the checker result on its last non-empty line, joined by '|'; nothing without one
  "$PY" - "$@" <<'EOF'
import json
import sys

lines = [line for line in open(sys.argv[1], encoding="utf-8").read().splitlines() if line.strip()]
try:
    result = json.loads(lines[-1])
except (IndexError, ValueError):
    sys.exit(0)
if isinstance(result, dict) and "failed" in result:
    print("|".join(str(result.get(key)) for key in sys.argv[2:]))
EOF
}

run_checker() {  # printout path, checker arguments: the printout is written once, and only if the checker returned a result
  local out=$1 tmp status=0
  shift
  tmp=$(mktemp "${TMPDIR:-/tmp}/after-step1.XXXXXX")
  PYTHONPATH="$ROOT" "$PY" experiments/check_dev_protocol.py "$@" >| "$tmp" || status=$?
  if [ -z "$(result_of "$tmp" failed)" ]; then
    rm -f "$tmp"
    refuse "the checker refused its inputs (its message is above), so $out was not written; stop for the owner"
  fi
  cat "$tmp" > "$out"
  rm -f "$tmp"
  return "$status"
}

check_a() {
  [ $# -eq 0 ] || usage
  require_python
  require_clean_head
  require_design
  local out list probe verdict design length status at count cells failed up down checked
  for out in "$STEP1_OUT" "$STEP2_OUT"; do [ ! -e "$out" ] || refuse "$out exists; each printout is written once"; done
  [ -f "$DEFECT_PRINTOUT" ] || refuse "no $DEFECT_PRINTOUT, the check whose report set 2026-11-30b checks"
  if ! git ls-files --error-unmatch "$PLANNER" >/dev/null 2>&1 || ! git diff --quiet HEAD -- "$PLANNER"; then
    refuse "the planner reference $PLANNER is not committed unchanged"
  fi
  list=$(final_list) || exit 2
  if [ -e "$FINAL" ]; then
    [ "$(cat "$FINAL")" = "$list" ] || refuse "$FINAL exists and is not the original reports of $REPORTS"
  else
    printf '%s\n' "$list" > "$FINAL"
  fi
  echo "$FINAL: $(printf '%s\n' "$list" | wc -l | tr -d ' ') original reports, no rerun"
  probe=$(awk -v name="$PROBE" '$1 == name {print $2}' "$FINAL")
  status=0
  # shellcheck disable=SC2046  # final_list admits only runs/train/train_<id>.json paths, which split safely
  run_checker "$STEP1_OUT" step1 --design "$DESIGN" --planner "$PLANNER" $(awk '{print $2}' "$FINAL") --probe "$probe" || status=$?
  IFS='|' read -r verdict design length <<<"$(result_of "$STEP1_OUT" verdict design length)"
  echo "step 1 under $design: $verdict, exit $status; printout $STEP1_OUT"
  if [ "$verdict" != CONVERGED ] || [ "$design" != "$DESIGN" ] || ! [[ $length =~ ^[1-9][0-9]*$ ]]; then
    echo "step 2 not run: step 1 did not print CONVERGED under $DESIGN with an L*" >&2
    exit 1
  fi
  at=$(awk -v want="$length" '{ l = $1; sub(/.*-/, "", l); if (l == want) print $2 }' "$FINAL")
  count=$(printf '%s\n' "$at" | awk 'NF { n++ } END { print n + 0 }')
  cells=$(awk '{ c = $1; sub(/-[0-9]+$/, "", c); print c }' "$FINAL" | sort -u | wc -l | tr -d ' ')
  [ "$count" = "$cells" ] || refuse "$count reports at L* = $length in $FINAL, not one for each of its $cells configurations"
  status=0
  # shellcheck disable=SC2086  # the same paths
  run_checker "$STEP2_OUT" step2 --design "$DESIGN" $at || status=$?
  IFS='|' read -r failed up down checked <<<"$(result_of "$STEP2_OUT" failed widen_upward widen_downward design)"
  echo "step 2 under $checked on the $count reports at L* = $length: failed $failed, widen upward $up, widen downward $down, exit $status; printout $STEP2_OUT"
  return "$status"
}

launcher_words() { sed -n "s/^$1=(\([^)]*\)).*/\1/p" "$LAUNCHER"; }  # the words of one array the val launcher defines

val_gate() {  # "L*|design|configurations" once step 1 and step 2 pass the gate tools/launch_val_selection.sh applies
  PYTHONPATH="$ROOT:$ROOT/experiments" "$PY" - "$STEP1_OUT" "$STEP2_OUT" <<'EOF'
import sys

from val_selection import DESIGN, check_step2, checker_result, load_design, step1_result  # the launcher's gate, from one place

try:
    step1 = step1_result(open(sys.argv[1], encoding="utf-8").read())
    step2 = checker_result(open(sys.argv[2], encoding="utf-8").read())
    check_step2(step2, step1["length"], load_design(DESIGN))
    if step2.get("design") != step1["design"]:  # the launcher's gate does not compare them; this runbook ran both under one design
        raise ValueError(f"step 2 ran under design {step2.get('design')!r}, not step 1's {step1['design']!r}")
except (KeyError, ValueError, OSError) as exc:
    sys.exit(f"refused: {exc}")
print(f"{step1['length']}|{step1['design']}|{len(load_design(DESIGN)['cells'])}")
EOF
}

require_val_ready() {  # sets LSTAR, NCELLS, SHA, STEP1_COMMIT: the launcher's gates, checked before anything leaves this machine
  require_python
  require_clean_head
  require_design
  local out summary design library changeable path
  for out in "$STEP1_OUT" "$STEP2_OUT"; do [ -f "$out" ] || refuse "no $out; run check-a first"; done
  summary=$(val_gate) || exit 2
  IFS='|' read -r LSTAR design NCELLS <<<"$summary"
  [ "$design" = "$DESIGN" ] || refuse "$STEP1_OUT is a verdict under design $design, not $DESIGN"
  STEP1_COMMIT=$(sed -n 's/^STEP1_COMMIT=\([0-9a-f]\{40\}\).*/\1/p' "$LAUNCHER")
  library=$(launcher_words LIBRARY)
  changeable=$(launcher_words CHANGEABLE)
  [ -n "$STEP1_COMMIT" ] && [ -n "$library" ] && [ -n "$changeable" ] || refuse "$LAUNCHER does not define STEP1_COMMIT, LIBRARY and CHANGEABLE as read here"
  git merge-base --is-ancestor "$STEP1_COMMIT" HEAD || refuse "step 1's commit $STEP1_COMMIT is not an ancestor of HEAD, so a bundle of HEAD would lack it"
  [ "$(git show "HEAD:$LAUNCH/head" 2>/dev/null)" = "$STEP1_COMMIT" ] || refuse "HEAD's $LAUNCH/head does not record step 1's commit $STEP1_COMMIT"
  # shellcheck disable=SC2086  # the launcher's own path lists
  git diff --quiet "$STEP1_COMMIT" HEAD -- $library || refuse "the training library ($library) differs from step 1's commit $STEP1_COMMIT"
  for path in $(git diff --name-only "$STEP1_COMMIT" HEAD -- experiments); do
    case " $changeable " in
      *" $path "*) ;;
      *) refuse "$path differs from step 1's commit $STEP1_COMMIT; under experiments/, $LAUNCHER lets only $changeable differ" ;;
    esac
  done
  SHA=$(git rev-parse HEAD)
}

cluster_env() {  # sets HOST, VENV, STEP1_CLONE and STAGE_DIR from the operator's environment, each fit to print unquoted
  HOST=${OCMDP_CLUSTER_HOST:-}
  VENV=${OCMDP_VENV:-}
  STEP1_CLONE=${OCMDP_STEP1_CLONE:-}
  STAGE_DIR=${OCMDP_STAGE_DIR:-${TMPDIR:-/tmp}}
  STAGE_DIR=${STAGE_DIR%/}
  [[ $HOST =~ ^[A-Za-z0-9._@-]+$ ]] || refuse "set OCMDP_CLUSTER_HOST to the ssh destination of the cluster's login node (letters, digits, '.', '_', '@', '-')"
  [[ $STEP1_CLONE =~ $SAFE ]] || refuse "set OCMDP_STEP1_CLONE to the step-1 clone's absolute cluster path (letters, digits, '.', '_', '-', '/'; no trailing '/')"
  [ -n "${STEP1_CLONE%/*}" ] || refuse "OCMDP_STEP1_CLONE must lie below a parent directory, where the val clone goes beside it"
  [[ $VENV =~ $SAFE ]] || refuse "set OCMDP_VENV to the cluster virtual environment's absolute path (letters, digits, '.', '_', '-', '/'; no trailing '/')"
  [[ $STAGE_DIR =~ $SAFE ]] || refuse "OCMDP_STAGE_DIR (or TMPDIR) must be an absolute local path of letters, digits, '.', '_', '-', '/'"
  case "$STAGE_DIR/" in "$ROOT"/*) refuse "OCMDP_STAGE_DIR must lie outside this checkout" ;; esac
}

cluster_paths() {  # sets PARENT, CLONE, INPUTS and STAGE, named by HEAD so that no two commits share a directory
  PARENT=${STEP1_CLONE%/*}
  CLONE=$PARENT/${STEP1_CLONE##*/}-val-${SHA:0:12}
  INPUTS=$PARENT/val-${SHA:0:12}-inputs
  STAGE=$STAGE_DIR/val-${SHA:0:12}-inputs
}

val_clone() {
  [ $# -eq 0 ] || usage
  cluster_env
  require_val_ready
  cluster_paths
  [ ! -e "$STAGE" ] || refuse "$STAGE exists; the staging copy is made once"
  cat <<EOF
# Val clone for HEAD $SHA (step 1 CONVERGED under $DESIGN at L* = $LSTAR; step 2 passed). Run these in order; stop at
# the first that fails.
#
# On this machine: bundle HEAD with its whole history (it holds step 1's commit $STEP1_COMMIT), with the two printouts
# the val launcher reads, and their SHA-256.
mkdir $STAGE
git -C $ROOT bundle create $STAGE/ocmdp.bundle HEAD
git -C $ROOT bundle verify $STAGE/ocmdp.bundle
cp $ROOT/$STEP1_OUT $ROOT/$STEP2_OUT $STAGE/
(cd $STAGE && shasum -a 256 ocmdp.bundle ${STEP1_OUT##*/} ${STEP2_OUT##*/} > SHA256SUMS)
# Copy it beside the step-1 clone; neither the inputs directory nor the val clone may exist yet.
ssh $HOST "test ! -e $INPUTS && test ! -e $CLONE"
scp -r $STAGE $HOST:$PARENT/
#
# On the cluster's login node: check the copy, clone the bundle into the new sibling directory at HEAD, and verify
# the clone with train_agent.git_state (HEAD's commit, clean code) using the virtual environment step 1 ran with.
cd $INPUTS && sha256sum -c SHA256SUMS
git clone --no-checkout $INPUTS/ocmdp.bundle $CLONE
cd $CLONE && git checkout --detach $SHA
git cat-file -e $STEP1_COMMIT^{commit} && test "\$(cat $LAUNCH/head)" = $STEP1_COMMIT
git status --porcelain --untracked-files=all   # prints nothing
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$CLONE $VENV/bin/python - $SHA <<'PY'
import sys
sys.path.insert(0, "experiments")
from train_agent import git_state
state = git_state()
print(state)
sys.exit(0 if state["commit"] == sys.argv[1] and state["dirty"] is False else "refused: the clone is not the val commit with clean code")
PY
EOF
}

val_submit() {
  [ $# -eq 2 ] || usage
  local platform=$1 hours=$2 account=${OCMDP_SLURM_ACCOUNT:-} constraint=${OCMDP_SLURM_CONSTRAINT:-} partition="" today max
  [[ $platform =~ ^[a-z0-9][a-z0-9-]*$ ]] || refuse "the platform label takes lower-case letters, digits and dashes, got '$platform'"
  [[ $hours =~ ^[1-9][0-9]*$ ]] || refuse "HOURS is a whole number of hours, got '$hours'"
  [ -n "$account" ] || refuse "set OCMDP_SLURM_ACCOUNT to the allocation to charge"
  [ -n "$constraint" ] || refuse "set OCMDP_SLURM_CONSTRAINT to the node feature step 1's cluster reports ran on"
  [ -z "${OCMDP_SLURM_PARTITION:-}" ] || partition="OCMDP_SLURM_PARTITION=$(printf '%q' "$OCMDP_SLURM_PARTITION") "
  cluster_env
  require_val_ready
  cluster_paths
  [ -d "$STAGE" ] || refuse "no staging copy $STAGE; run the commands val-clone prints first"
  today=$(grep -c "^$(date +%F)" runs/ledger.txt || true)
  max=$(grep -E 'max_training_runs:' budget.yaml | grep -oE '[0-9]+' | head -n 1)
  [ $((today + NCELLS)) -le "${max:-0}" ] || refuse "$NCELLS val jobs would pass today's budget of ${max:-0} runs ($today used); stop for the owner"
  cat <<EOF
# Val submission at L* = $LSTAR: $NCELLS jobs, one per configuration, from the val clone at HEAD $SHA. Today's ledger
# holds $today lines of a budget of $max, so run it today (the launcher's budget check uses that count).
#
# On the cluster's login node:
cd $CLONE && test ! -e $INPUTS/submit-$LSTAR.txt && OCMDP_SLURM_ACCOUNT=$(printf '%q' "$account") OCMDP_SLURM_CONSTRAINT=$(printf '%q' "$constraint") ${partition}OCMDP_VENV=$VENV OCMDP_LOCK=$SHA OCMDP_STEP1_VERDICT=$INPUTS/${STEP1_OUT##*/} OCMDP_STEP2_VERDICT=$INPUTS/${STEP2_OUT##*/} OCMDP_LEDGER_TODAY=$today bash $LAUNCHER submit $LSTAR $platform $hours 2>&1 | tee $INPUTS/submit-$LSTAR.txt
#
# On this machine, once it has returned: the ledger lines, $NCELLS of the form <date>T<time>|val|, one per job the
# launcher submitted, go into this checkout's runs/ledger.txt. They are appended only when their count equals the
# launcher's closing count; if that line is missing, the launcher stopped partway: append one line for each
# "ledger line:" it printed and stop for the owner.
test ! -e $STAGE/submit-$LSTAR.txt && scp $HOST:$INPUTS/submit-$LSTAR.txt $STAGE/
n=\$(grep -c '^ledger line: ' $STAGE/submit-$LSTAR.txt); grep -q "^\$n val job(s) submitted:" $STAGE/submit-$LSTAR.txt && sed -n 's/^ledger line: //p' $STAGE/submit-$LSTAR.txt >> $ROOT/runs/ledger.txt
EOF
}

case "${1:-}" in
  check-a) shift; check_a "$@" ;;
  val-clone) shift; val_clone "$@" ;;
  val-submit) shift; val_submit "$@" ;;
  *) usage ;;
esac
