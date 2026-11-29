#!/usr/bin/env bash
# Slurm launches of the 2026-11-30 step-1 design (experiments/step1_designs.json) on a CPU cluster: one job per
# report, its 40 seed pairs as 40 local worker processes on 40 cores of one node, every job pinned to one node
# feature (one CPU type) so the platform carries one fingerprint.
#
# Run on the cluster's login node from a clone checked out at the commit the planner reference and the Modal
# probes ran (runs/train/launches/step1_2026_11_30/head), with a virtual environment outside the clone holding the
# versions the Modal image pins (experiments/modal_backend.py: numpy, gymnasium and torch's CPU build), so the
# reports share one commit and code state with the Modal reports.
#
#   export OCMDP_SLURM_ACCOUNT=<allocation> OCMDP_SLURM_CONSTRAINT=<node feature> OCMDP_VENV=<virtual environment> \
#          OCMDP_LOCK=<locked commit>
#   bash tools/launch_step1_slurm.sh smoke DIR                       # a 2 400- and a 4 800-decision pair for timing, and the
#                                                                    # job fingerprint on three nodes; writes only under DIR
#   bash tools/launch_step1_slurm.sh submit HOURS ID LENGTH [...]     # one job per report, HOURS its time limit
#
# Reports land in this clone's runs/train and are copied unchanged into the main checkout's runs/train. The
# ledger line of each submitted report is written in the main checkout, which holds runs/ledger.txt.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
: "${OCMDP_SLURM_ACCOUNT:?set the allocation to charge}" "${OCMDP_SLURM_CONSTRAINT:?set the node feature of one CPU type}"
: "${OCMDP_VENV:?set the virtual environment}" "${OCMDP_LOCK:?set the locked commit}"
PARTITION=${OCMDP_SLURM_PARTITION:-standard}
PLATFORM=${OCMDP_SLURM_PLATFORM:-hpc-a}  # the label reports record; not the cluster's or a person's name
WORKERS=40
SEEDS=$(seq 0 39 | tr '\n' ' ')
LOGS="$ROOT/slurm-logs"  # outside the code paths train_agent.py hashes
# cell id | condition | --set arguments, as in tools/launch_step1_2026_11_30.sh
CELLS=(
  "f0|c-given|temperature=fixed alpha=0"
  "f0.01|c-given|temperature=fixed alpha=0.01"
  "f0.03|c-given|temperature=fixed alpha=0.03"
  "f0.1|c-given|temperature=fixed alpha=0.1"
  "f0.3|c-given|temperature=fixed alpha=0.3"
  "f1|c-given|temperature=fixed alpha=1"
  "f3|c-given|temperature=fixed alpha=3"
  "c0.77|c-given|temperature=auto target_fraction=0.77"
  "c0.89|c-given|temperature=auto target_fraction=0.89"
  "nc0.89|no-c|temperature=auto target_fraction=0.89"
  "f0.01d|c-given|temperature=fixed alpha=0.01 critic_entropy=0"
  "f0.03d|c-given|temperature=fixed alpha=0.03 critic_entropy=0"
  "f0.1d|c-given|temperature=fixed alpha=0.1 critic_entropy=0"
  "f0.3d|c-given|temperature=fixed alpha=0.3 critic_entropy=0"
  "f1d|c-given|temperature=fixed alpha=1 critic_entropy=0"
  "f3d|c-given|temperature=fixed alpha=3 critic_entropy=0"
  "c0.77d|c-given|temperature=auto target_fraction=0.77 critic_entropy=0"
  "c0.89d|c-given|temperature=auto target_fraction=0.89 critic_entropy=0"
  "nc0.89d|no-c|temperature=auto target_fraction=0.89 critic_entropy=0"
)
# one thread per job; this clone's ocmdp; no bytecode writes, which race on a shared parallel file system when many
# processes first import torch at once (compile the environment and the clone once on the login node instead)
ENV_LINE="export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT"

require_locked_clean() {  # the checker refuses reports from another commit or from uncommitted code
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
    dir=${2:?directory for the smoke reports, outside runs/}
    mkdir -p "$dir"
    for length in 2400 4800; do  # the shortest length the training's warm-up allows is above 600
      { sbatch_common 1 1 30 "s1-smoke-$length" "$dir/smoke-$length.out"
        echo "/usr/bin/time -p $OCMDP_VENV/bin/python experiments/train_agent.py --tier dev --condition c-given --platform $PLATFORM --backend local --workers 1 --class-sizes 8 5 4 2 1 --sigmas 0.0 --seeds 0 --quarters $length --episodes 10 --set temperature=fixed alpha=0.3 --out $dir"
      } | sbatch --parsable
    done
    { sbatch_common 3 1 30 "s1-smoke-fingerprint" "$dir/fingerprint.out"
      echo "srun $OCMDP_VENV/bin/python -c 'import socket, sys; sys.path.insert(0, \"experiments\"); import train_agent; print(socket.gethostname(), train_agent.platform_fields()[\"platform_fingerprint\"])'"
    } | sbatch --parsable ;;
  submit)
    require_locked_clean
    hours=${2:?time limit in hours}; shift 2
    while [ $# -ge 2 ]; do
      id=$1 length=$2; shift 2
      row=$(printf '%s\n' "${CELLS[@]}" | grep "^$id|") || { echo "unknown cell $id" >&2; exit 2; }
      IFS='|' read -r _ condition set <<<"$row"
      # OCMDP_SLURM_LOG_SUFFIX names a backup of a running report (a second job with a longer limit) apart from the original
      tag="$id-$length${OCMDP_SLURM_LOG_SUFFIX:-}"
      { sbatch_common 1 "$WORKERS" "$((hours * 60))" "s1-$tag" "$LOGS/$tag.out"
        # many jobs importing torch at once from the shared file system occasionally fail to read a source file at
        # start-up; a failure within the first 15 minutes, before training is under way, is retried up to three times
        cmd="$OCMDP_VENV/bin/python experiments/train_agent.py --tier dev --condition $condition --platform $PLATFORM --backend local --workers $WORKERS --class-sizes 8 5 4 2 1 --sigmas 0.0 --seeds $SEEDS --quarters $length --episodes 10 --set $set --out runs/train"
        printf '%s\n' 'for attempt in 1 2 3; do' '  t0=$(date +%s)' "  $cmd && exit 0" \
          '  [ $(( $(date +%s) - t0 )) -lt 900 ] || exit 1' '  echo "start-up failure, retrying (attempt $attempt)" >&2' \
          '  sleep $(( 30 + RANDOM % 90 ))' 'done' 'exit 1'
      } | sbatch --parsable | sed "s/^/$id $length${OCMDP_SLURM_LOG_SUFFIX:+ backup} job /"
    done ;;
  *) echo "usage: $0 smoke DIR | submit HOURS ID LENGTH [ID LENGTH ...]" >&2; exit 64 ;;
esac
