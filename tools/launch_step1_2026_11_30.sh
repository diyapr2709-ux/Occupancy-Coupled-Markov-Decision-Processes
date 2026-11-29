#!/usr/bin/env bash
# Launches of the 2026-11-30 step-1 design (arena/2026-11-28-step1-redesign-outcome.md, experiments/step1_designs.json)
# on Modal, split across two workspaces by whole configuration.
#
#   export OCMDP_MODAL_PROFILE_A=<modal profile of workspace a> OCMDP_MODAL_PROFILE_B=<modal profile of workspace b>
#   bash tools/launch_step1_2026_11_30.sh planner         # planner reference at the launch commit (local, minutes); locks the commit
#   bash tools/launch_step1_2026_11_30.sh probe           # the two probe reports: 12 000 decisions of fixed 0.3 (workspace a) and fixed 1 (b)
#   bash tools/launch_step1_2026_11_30.sh probe-summary   # fingerprint counts and per-seed pair seconds only, and the timeout go/no-go
#   bash tools/launch_step1_2026_11_30.sh rest            # every other report, longest lengths first, at most MAX_DRIVERS at once
#   bash tools/launch_step1_2026_11_30.sh cell ID LENGTH  # relaunch one report, e.g. after a lost driver
#   bash tools/launch_step1_2026_11_30.sh check           # the checker on all 76 reports with the two probes
#
# The probes are two of the design's 76 reports, so nothing is spent twice; between `probe` and `rest` read only
# what `probe-summary` prints. Each training launch appends its own line to runs/ledger.txt, as the repository's
# tier hook does for a launch it sees, and refuses when the day's count reaches budget.yaml's max_training_runs.
# Every launch must run from the commit `planner` recorded: the checker refuses a report set from mixed commits,
# so no commit or pull may happen until every launch has started. The local drivers must stay alive while their
# Modal jobs run (up to the 24 h job timeout): run this from a terminal on AC power; each driver runs under
# caffeinate so the machine does not sleep. Dev tier only: no val or test seed is touched.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=.venv/bin/python
[ -x "$PY" ] || PY=.venv/Scripts/python
SEEDS=$(seq 0 39 | tr '\n' ' ')
LENGTHS=(96000 48000 24000 12000)  # longest first, so the long jobs start earliest
MAX_DRIVERS=${OCMDP_MAX_DRIVERS:-24}  # local driver processes at once (about 240 MB each)
JOB_TIMEOUT_S=86400
# cell id | condition | --set arguments | workspace (a or b)
CELLS=(
  "f0|c-given|temperature=fixed alpha=0|a"
  "f0.01|c-given|temperature=fixed alpha=0.01|b"
  "f0.03|c-given|temperature=fixed alpha=0.03|a"
  "f0.1|c-given|temperature=fixed alpha=0.1|b"
  "f0.3|c-given|temperature=fixed alpha=0.3|a"
  "f1|c-given|temperature=fixed alpha=1|b"
  "f3|c-given|temperature=fixed alpha=3|a"
  "c0.77|c-given|temperature=auto target_fraction=0.77|b"
  "c0.89|c-given|temperature=auto target_fraction=0.89|a"
  "nc0.89|no-c|temperature=auto target_fraction=0.89|b"
  # the decoupled discrete SAC: no entropy bonus in the critic's target, for both agents (fixed 0 has none to remove)
  "f0.01d|c-given|temperature=fixed alpha=0.01 critic_entropy=0|b"
  "f0.03d|c-given|temperature=fixed alpha=0.03 critic_entropy=0|a"
  "f0.1d|c-given|temperature=fixed alpha=0.1 critic_entropy=0|b"
  "f0.3d|c-given|temperature=fixed alpha=0.3 critic_entropy=0|a"
  "f1d|c-given|temperature=fixed alpha=1 critic_entropy=0|b"
  "f3d|c-given|temperature=fixed alpha=3 critic_entropy=0|a"
  "c0.77d|c-given|temperature=auto target_fraction=0.77 critic_entropy=0|b"
  "c0.89d|c-given|temperature=auto target_fraction=0.89 critic_entropy=0|a"
  "nc0.89d|no-c|temperature=auto target_fraction=0.89 critic_entropy=0|b"
)
PROBES=("f0.3:12000" "f1:12000")
LOG=runs/train/launches/step1_2026_11_30
mkdir -p "$LOG"

require_clean() {  # the checker refuses a report from uncommitted code, so a launch from a dirty tree would spend for nothing
  if ! git diff --quiet HEAD -- ocmdp experiments pyproject.toml seeds.yaml || \
     [ -n "$(git ls-files --others --exclude-standard -- ocmdp experiments)" ]; then
    echo "refused: uncommitted or untracked code under ocmdp/ or experiments/; commit first" >&2
    exit 2
  fi
}

require_locked_commit() {  # every report and the planner reference must share one commit
  [ -f "$LOG/head" ] || { echo "refused: run 'planner' first; it records the launch commit" >&2; exit 2; }
  [ "$(git rev-parse HEAD)" = "$(cat "$LOG/head")" ] || { echo "refused: HEAD moved since 'planner' ($(cat "$LOG/head")); the reports must share one commit" >&2; exit 2; }
}

profile_of() {
  local p
  case "$1" in a) p=${OCMDP_MODAL_PROFILE_A:-} ;; b) p=${OCMDP_MODAL_PROFILE_B:-} ;; esac
  [ -n "$p" ] || { echo "refused: set OCMDP_MODAL_PROFILE_A and OCMDP_MODAL_PROFILE_B to the two Modal profiles" >&2; exit 2; }
  printf '%s' "$p"
}

record_ledger_line() {  # the tier hook's ledger line, written here because the hook does not see commands inside this script
  local max used
  max=$(grep -E 'max_training_runs:' budget.yaml | grep -oE '[0-9]+' | head -n 1)
  used=$(grep -c "^$(date +%F)" runs/ledger.txt 2>/dev/null || true)
  if [ "${used:-0}" -ge "${max:-0}" ]; then
    echo "refused: today's budget of ${max:-0} runs is spent" >&2
    return 2
  fi
  echo "$(date +%FT%T)|dev|" >> runs/ledger.txt
}

launch() {  # cell id, length; returns the training script's exit code
  local id=$1 length=$2 row condition set ws profile
  row=$(printf '%s\n' "${CELLS[@]}" | grep "^$id|") || { echo "unknown cell $id" >&2; return 2; }
  IFS='|' read -r _ condition set ws <<<"$row"
  profile=$(profile_of "$ws")
  record_ledger_line || return 2
  echo "== $id at $length on workspace $ws ($(date +%T))"
  # shellcheck disable=SC2086
  MODAL_PROFILE="$profile" caffeinate -dimsu "$PY" experiments/train_agent.py --tier dev --condition "$condition" --platform "modal-$ws" --backend modal \
    --class-sizes 8 5 4 2 1 --sigmas 0.0 --seeds $SEEDS --quarters "$length" --episodes 10 --set $set --out runs/train \
    >"$LOG/$id-$length.log" 2>&1
}

is_probe() { printf '%s\n' "${PROBES[@]}" | grep -qx "$1:$2"; }

run_all() {  # (id length) pairs on stdin; at most MAX_DRIVERS at once; fails if any launch failed
  local pids=() names=() failed=0 id length i
  while read -r id length; do
    while [ "$(jobs -rp | wc -l | tr -d ' ')" -ge "$MAX_DRIVERS" ]; do sleep 5; done
    launch "$id" "$length" & pids+=($!); names+=("$id-$length")
  done
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then echo "FAILED: ${names[$i]} (see $LOG/${names[$i]}.log)" >&2; failed=1; fi
  done
  return $failed
}

case "${1:-}" in
  planner)
    require_clean
    git rev-parse HEAD > "$LOG/head"
    "$PY" experiments/planner_restarts.py --class-sizes 8 5 4 2 1 --planner-seeds 5 | tee "$LOG/planner.log" ;;
  probe)
    require_clean; require_locked_commit
    for p in "${PROBES[@]}"; do echo "${p%%:*} ${p##*:}"; done | run_all ;;
  probe-summary)
    "$PY" - "$LOG" "$JOB_TIMEOUT_S" <<'EOF'
import json, re, sys
from collections import defaultdict
from pathlib import Path
log_dir, timeout = Path(sys.argv[1]), float(sys.argv[2])
go = True
for log in sorted(log_dir.glob("*-12000.log")):
    m = re.search(r"Report: (\S+\.json)", log.read_text(encoding="utf-8", errors="replace"))
    if not m:
        print(f"{log.name}: no report yet"); go = False; continue
    r = json.loads(Path(m.group(1)).read_text(encoding="utf-8"))
    jobs = defaultdict(set)  # fingerprint -> seeds (one job per seed)
    pair = defaultdict(float)
    for x in r["runs"]:
        jobs[x["host"]["fingerprint"]["platform_fingerprint"]].add(x["seed"])
        pair[x["seed"]] += x.get("seconds", 0.0)
    counts = sorted((len(seeds) for seeds in jobs.values()), reverse=True)
    singletons = sum(c == 1 for c in counts)  # a CPU type seen once is likely to be met again unseen by the later jobs
    longest = max(pair.values())
    projected = 8 * longest + 300  # a 96 000-decision pair is at most eight times a 12 000-decision one, plus the per-container canary
    timing_ok, coverage_ok = projected <= 0.8 * timeout, singletons == 0
    go &= timing_ok and coverage_ok
    print(f"{log.name}: platform {r['platform']}, jobs per fingerprint {counts}, longest seed pair {longest:.0f} s, "
          f"projected 96k pair {projected:.0f} s against 0.8 x {timeout:.0f} s -> timing {'GO' if timing_ok else 'NO-GO'}, "
          f"fingerprint coverage {'GO' if coverage_ok else f'NO-GO ({singletons} seen once)'}")
print("PROBE GO" if go else "PROBE NO-GO: stop for the owner")
EOF
    ;;
  rest)
    require_clean; require_locked_commit
    for length in "${LENGTHS[@]}"; do
      for row in "${CELLS[@]}"; do id=${row%%|*}; is_probe "$id" "$length" || echo "$id $length"; done
    done | run_all ;;
  cell)
    require_clean; require_locked_commit
    echo "${2:?cell id} ${3:?length}" | run_all ;;
  check)
    reports=$(grep -ho "Report: \S*\.json" "$LOG"/[a-z]*-[0-9]*.log | sed 's/Report: //' | sort -u)
    probes=$(for p in "${PROBES[@]}"; do grep -ho "Report: \S*\.json" "$LOG/${p%%:*}-${p##*:}.log" | sed 's/Report: //'; done)
    planner=$(grep -ho "Report: \S*\.json" "$LOG/planner.log" | sed 's/Report: //')
    # shellcheck disable=SC2086
    "$PY" experiments/check_dev_protocol.py step1 --design 2026-11-30 --planner "$planner" $reports --probe $probes ;;
  *) echo "usage: $0 planner|probe|probe-summary|rest|cell ID LENGTH|check" >&2; exit 64 ;;
esac
