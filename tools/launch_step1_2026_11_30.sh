#!/usr/bin/env bash
# Launches of the 2026-11-30 step-1 design (arena/2026-11-28-step1-redesign-outcome.md, experiments/step1_designs.json)
# on Modal, split across the two workspaces by whole cell.
#
#   bash tools/launch_step1_2026_11_30.sh planner     # the planner reference at the design's commit (local, minutes)
#   bash tools/launch_step1_2026_11_30.sh probe       # the two probe reports: 12 000 decisions of fixed 0.3 (workspace a) and fixed 1 (workspace b)
#   bash tools/launch_step1_2026_11_30.sh rest        # every other report, the cells of each workspace in parallel
#   bash tools/launch_step1_2026_11_30.sh check       # the checker on all 40 reports with the two probes
#
# The probes are two of the design's 40 reports, so nothing is spent twice; after them, read only their
# fingerprint sets and per-run seconds (the `probe-summary` subcommand prints exactly those) before `rest`.
# Every launch goes through the repository's tier hook, which records it in runs/ledger.txt; the 40
# training launches fill one day's cap of 40 in budget.yaml, so launch on a day with no other launch or
# have the owner raise the cap. Dev tier only: no val or test seed is touched.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=.venv/bin/python
[ -x "$PY" ] || PY=.venv/Scripts/python
SEEDS=$(seq 0 39 | tr '\n' ' ')
LENGTHS=(12000 24000 48000 96000)
# cell id | condition | --set arguments | workspace profile | platform label
CELLS=(
  "f0|c-given|temperature=fixed alpha=0|diya-027|modal-a"
  "f0.01|c-given|temperature=fixed alpha=0.01|diyapr|modal-b"
  "f0.03|c-given|temperature=fixed alpha=0.03|diya-027|modal-a"
  "f0.1|c-given|temperature=fixed alpha=0.1|diyapr|modal-b"
  "f0.3|c-given|temperature=fixed alpha=0.3|diya-027|modal-a"
  "f1|c-given|temperature=fixed alpha=1|diyapr|modal-b"
  "f3|c-given|temperature=fixed alpha=3|diya-027|modal-a"
  "c0.77|c-given|temperature=auto target_fraction=0.77|diyapr|modal-b"
  "c0.89|c-given|temperature=auto target_fraction=0.89|diya-027|modal-a"
  "nc0.89|no-c|temperature=auto target_fraction=0.89|diyapr|modal-b"
)
PROBES=("f0.3:12000" "f1:12000")
LOG=runs/train/launches/step1_2026_11_30
mkdir -p "$LOG"

launch() {  # cell id, length
  local id=$1 length=$2 row condition set profile label
  row=$(printf '%s\n' "${CELLS[@]}" | grep "^$id|")
  IFS='|' read -r _ condition set profile label <<<"$row"
  echo "== $id at $length on $profile ($label)"
  # shellcheck disable=SC2086
  MODAL_PROFILE="$profile" "$PY" experiments/train_agent.py --tier dev --condition "$condition" --platform "$label" --backend modal \
    --class-sizes 8 5 4 2 1 --sigmas 0.0 --seeds $SEEDS --quarters "$length" --episodes 10 --set $set --out runs/train \
    >"$LOG/$id-$length.log" 2>&1
}

is_probe() { printf '%s\n' "${PROBES[@]}" | grep -qx "$1:$2"; }

case "${1:-}" in
  planner)
    "$PY" experiments/planner_restarts.py --class-sizes 8 5 4 2 1 --planner-seeds 5 ;;
  probe)
    for p in "${PROBES[@]}"; do launch "${p%%:*}" "${p##*:}" & done; wait ;;
  probe-summary)
    "$PY" - "$LOG" <<'EOF'
import json, re, sys
from pathlib import Path
for log in sorted(Path(sys.argv[1]).glob("*-12000.log")):
    m = re.search(r"Report: (\S+\.json)", log.read_text(encoding="utf-8", errors="replace"))
    if not m:
        print(f"{log.name}: no report yet"); continue
    r = json.loads(Path(m.group(1)).read_text(encoding="utf-8"))
    fps = {x["host"]["fingerprint"]["platform_fingerprint"] for x in r["runs"]}
    secs = sorted(x.get("seconds", 0) for x in r["runs"])
    print(f"{log.name}: platform {r['platform']}, {len(fps)} fingerprint(s), seconds per run min {secs[0]:.0f} median {secs[len(secs)//2]:.0f} max {secs[-1]:.0f}")
EOF
    ;;
  rest)
    for row in "${CELLS[@]}"; do
      id=${row%%|*}
      ( for length in "${LENGTHS[@]}"; do is_probe "$id" "$length" || launch "$id" "$length" & done; wait ) &
    done
    wait ;;
  check)
    reports=$(grep -ho "Report: \S*\.json" "$LOG"/*.log | sed 's/Report: //' | sort -u)
    probes=$(for p in "${PROBES[@]}"; do grep -ho "Report: \S*\.json" "$LOG/${p%%:*}-${p##*:}.log" | sed 's/Report: //'; done)
    planner=$(ls -t runs/planner/planner_*.json | head -n 1)
    # shellcheck disable=SC2086
    "$PY" experiments/check_dev_protocol.py step1 --design 2026-11-30 --planner "$planner" $reports --probe $probes ;;
  *) echo "usage: $0 planner|probe|probe-summary|rest|check" >&2; exit 64 ;;
esac
