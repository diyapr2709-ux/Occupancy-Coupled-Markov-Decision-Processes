#!/usr/bin/env bash
# Three exploratory, dev-tier, planner-only phase sweeps on Modal, with the sigma grid extended below 0.1.
#
#   bash tools/launch_fine_sigma_sweeps.sh            # launches all three, one after the other
#   bash tools/launch_fine_sigma_sweeps.sh base       # or one of: base, kappa, delta; base alone is the input claim_a_family_gate.py needs
#
# Purpose: learn whether the lines that sit at the grid's floor (sigma 0.1) in the Claim A maps cross
# at all between 0 and 0.1. The result is exploratory and informs the grid of the next Claim A family;
# it compares nothing with the held-out test and changes no preregistered sentence
# (decisions/2026-11-28.md, "A Modal launch was proposed and not made").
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

launch() {  # name, workspace profile, platform label, extra arguments
  local name=$1 profile=$2 label=$3; shift 3
  echo "== $name on workspace $profile"
  MODAL_PROFILE="$profile" "$PY" experiments/sweep_phase_diagram.py "${COMMON[@]}" --platform "$label" "$@"
}

which=${1:-all}
case "$which" in base|kappa|delta|all) ;; *) echo "usage: $0 [base|kappa|delta|all]" >&2; exit 64 ;; esac
[ "$which" = base ]  || [ "$which" = all ] && launch base  diya-027 modal-a
[ "$which" = kappa ] || [ "$which" = all ] && launch kappa diyapr   modal-b --kappa 0.2
[ "$which" = delta ] || [ "$which" = all ] && launch delta diya-027 modal-a --delta 0.1
exit 0
