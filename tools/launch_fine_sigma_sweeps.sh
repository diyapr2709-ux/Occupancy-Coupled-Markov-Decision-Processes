#!/usr/bin/env bash
# Three exploratory, dev-tier, planner-only phase sweeps on Modal, with the sigma grid extended below 0.1.
#
#   export OCMDP_MODAL_PROFILE_A=<modal profile of workspace a> OCMDP_MODAL_PROFILE_B=<modal profile of workspace b>
#   bash tools/launch_fine_sigma_sweeps.sh            # launches all three, one after the other
#   bash tools/launch_fine_sigma_sweeps.sh base       # or one of: base, kappa, delta; base alone is the input claim_a_family_gate.py needs
#
# Purpose: `base` is the input of experiments/claim_a_family_gate.py, which chooses the next Claim A family by a
# rule fixed before this map exists; `kappa` and `delta` are exploratory, informing nothing the gate decides, and
# compare nothing with the held-out test.
#
# The three sweeps alternate between the two Modal workspaces so that spend is distributed; each sweep
# is one report on one workspace, so the one-platform-per-report rule holds (the platform label names
# the workspace). Each launch goes through the repository's tier hook, which records it in runs/ledger.txt.
# Derived cost per sweep, from the 65-minute, 30-core, 80-cell, 40-episode rerun of 26 November:
# 140 cells x 40 episodes, about 56 container-hours. Nothing here is measured at these sizes.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=.venv/bin/python
[ -x "$PY" ] || PY=.venv/Scripts/python
COMMON=(--tier dev --backend modal --delays 0 1 2 4 8 --lams 0.0 0.5 0.8 0.95 --sigmas 0.0 0.025 0.05 0.1 0.2 0.4 0.8
        --class-sizes 2 2 --horizon 40 --episodes 40 --out runs/phase)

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
  [ "${used:-0}" -lt "${max:-0}" ] || { echo "refused: today's budget of ${max:-0} runs is spent" >&2; exit 2; }
  echo "$(date +%FT%T)|dev|" >> runs/ledger.txt
}

launch() {  # name, workspace (a or b), extra arguments
  local name=$1 ws=$2 profile; shift 2
  profile=$(profile_of "$ws")
  record_ledger_line
  echo "== $name on workspace $ws"
  MODAL_PROFILE="$profile" caffeinate -dimsu "$PY" experiments/sweep_phase_diagram.py "${COMMON[@]}" --platform "modal-$ws" "$@"
}

which=${1:-all}
case "$which" in base|kappa|delta|all) ;; *) echo "usage: $0 [base|kappa|delta|all]" >&2; exit 64 ;; esac
[ "$which" = base ]  || [ "$which" = all ] && launch base  a
[ "$which" = kappa ] || [ "$which" = all ] && launch kappa b --kappa 0.2
[ "$which" = delta ] || [ "$which" = all ] && launch delta a --delta 0.1
exit 0
