#!/usr/bin/env bash
# Slurm launches of the 2026-12-05 OC-SAC against SAC dev diagnostics (decisions/2026-12-05-oc-sac-vs-sac.md) on a CPU
# cluster, mirroring tools/launch_step1_slurm.sh: one job per report, its 40 seed pairs as 40 local worker processes on
# 40 cores of one node, every job pinned to one node feature so the platform carries one fingerprint. Dev tier only.
#
# Run on the cluster's login node from a clone at the commit named by OCMDP_LOCK, with a virtual environment outside the
# clone holding the pinned versions (experiments/modal_backend.py):
#
#   export OCMDP_SLURM_ACCOUNT=<allocation> OCMDP_SLURM_CONSTRAINT=<node feature> OCMDP_VENV=<virtual environment> \
#          OCMDP_LOCK=<locked commit>
#   bash tools/launch_dev_diagnostics_slurm.sh smoke DIR                  # one 12 000-decision pair for timing; writes only under DIR
#   bash tools/launch_dev_diagnostics_slurm.sh submit HOURS ID LENGTH [...]  # one training job per (cell, length), HOURS its time limit
#   bash tools/launch_dev_diagnostics_slurm.sh evaluate HOURS REPORT [...]   # the robustness family on each report's checkpoints
#
# Reports land in this clone's runs/oc_sac_vs_sac and are copied unchanged into the main checkout's runs/oc_sac_vs_sac.
# Every launch is one line in the main checkout's runs/ledger.txt, written there by hand as tools/launch_step1_slurm.sh's were.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
: "${OCMDP_SLURM_ACCOUNT:?set the allocation to charge}" "${OCMDP_SLURM_CONSTRAINT:?set the node feature of one CPU type}"
: "${OCMDP_VENV:?set the virtual environment}" "${OCMDP_LOCK:?set the locked commit}"
PARTITION=${OCMDP_SLURM_PARTITION:-standard}
PLATFORM=${OCMDP_SLURM_PLATFORM:-hpc-a}  # the label reports record; not the cluster's or a person's name
WORKERS=40
SEEDS=$(seq 0 39 | tr '\n' ' ')
OUT=runs/oc_sac_vs_sac
LOGS="$ROOT/slurm-logs"  # outside the code paths train_agent.py hashes
# cell id | --set arguments (both agents) | per-agent arguments; lengths are given at submission (6000 12000 24000 48000)
CELLS=(
  "sel|temperature=fixed|--set-oc-sac alpha=0.03 --set-sac alpha=0.1"
  "f0|temperature=fixed alpha=0|"
  "f0.03|temperature=fixed alpha=0.03|"
  "f0.1|temperature=fixed alpha=0.1|"
  "f0.3|temperature=fixed alpha=0.3|"
  "f1|temperature=fixed alpha=1|"
  "occ0.03|temperature=fixed alpha=0.03 entropy_of=occupancy|"
  "occ0.1|temperature=fixed alpha=0.1 entropy_of=occupancy|"
  "occ0.3|temperature=fixed alpha=0.3 entropy_of=occupancy|"
  "occ1|temperature=fixed alpha=1 entropy_of=occupancy|"
)
ENV_LINE="export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT"

require_locked_clean() {
  [ "$(git rev-parse HEAD)" = "$OCMDP_LOCK" ] || { echo "refused: HEAD is not the locked commit $OCMDP_LOCK" >&2; exit 2; }
  if ! git diff --quiet HEAD -- ocmdp experiments pyproject.toml seeds.yaml || \
     [ -n "$(git ls-files --others --exclude-standard -- ocmdp experiments)" ]; then
    echo "refused: uncommitted or untracked code under ocmdp/ or experiments/" >&2; exit 2
  fi
}

sbatch_common() {  # nodes, cores per node, minutes, job name, log file
  printf '%s\n' "#!/usr/bin/env bash" "#SBATCH --account=$OCMDP_SLURM_ACCOUNT" "#SBATCH --partition=$PARTITION" \
    "#SBATCH --constraint=$OCMDP_SLURM_CONSTRAINT" "#SBATCH --nodes=$1" "#SBATCH --ntasks-per-node=1" "#SBATCH --cpus-per-task=$2" \
    "#SBATCH --time=$3" "#SBATCH --job-name=$4" "#SBATCH --output=$5" "set -euo pipefail" "cd $ROOT" "$ENV_LINE"
}

mkdir -p "$LOGS"
case "${1:-}" in
  smoke)
    require_locked_clean
    dir=${2:?directory for the smoke report, outside runs/}
    mkdir -p "$dir"
    { sbatch_common 1 1 60 "dd-smoke" "$dir/smoke.out"
      echo "/usr/bin/time -p $OCMDP_VENV/bin/python experiments/train_agent.py --tier dev --condition c-given --platform $PLATFORM --backend local --workers 1 --class-sizes 8 5 4 2 1 --sigmas 0.0 --seeds 0 --quarters 12000 --episodes 10 --set temperature=fixed alpha=0.1 --out $dir"
    } | sbatch --parsable ;;
  submit)
    require_locked_clean
    hours=${2:?time limit in hours}; shift 2
    while [ $# -ge 2 ]; do
      id=$1 length=$2; shift 2
      row=$(printf '%s\n' "${CELLS[@]}" | grep "^$id|") || { echo "unknown cell $id" >&2; exit 2; }
      IFS='|' read -r _ set per_agent <<<"$row"
      tag="$id-$length"
      { sbatch_common 1 "$WORKERS" "$((hours * 60))" "dd-$tag" "$LOGS/$tag.out"
        cmd="$OCMDP_VENV/bin/python experiments/train_agent.py --tier dev --condition c-given --platform $PLATFORM --backend local --workers $WORKERS --class-sizes 8 5 4 2 1 --sigmas 0.0 --seeds $SEEDS --quarters $length --episodes 10 --set $set $per_agent --out $OUT"
        printf '%s\n' 'for attempt in 1 2 3; do' '  t0=$(date +%s)' "  $cmd && exit 0" \
          '  [ $(( $(date +%s) - t0 )) -lt 900 ] || exit 1' '  echo "start-up failure, retrying (attempt $attempt)" >&2' \
          '  sleep $(( 30 + RANDOM % 90 ))' 'done' 'exit 1'
      } | sbatch --parsable | sed "s/^/$id $length job /"
    done ;;
  evaluate)
    require_locked_clean
    hours=${2:?time limit in hours}; shift 2
    for report in "$@"; do
      tag="eval-$(basename "$report" .json)"
      { sbatch_common 1 "$WORKERS" "$((hours * 60))" "dd-$tag" "$LOGS/$tag.out"
        echo "$OCMDP_VENV/bin/python experiments/evaluate_checkpoints.py $report --family robustness --workers $WORKERS --out $OUT/eval"
      } | sbatch --parsable | sed "s/^/$tag job /"
    done ;;
  *) echo "usage: $0 smoke DIR | submit HOURS ID LENGTH [ID LENGTH ...] | evaluate HOURS REPORT [REPORT ...]" >&2; exit 64 ;;
esac
