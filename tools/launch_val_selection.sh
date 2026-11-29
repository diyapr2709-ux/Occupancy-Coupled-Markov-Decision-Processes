#!/usr/bin/env bash
# Slurm launches of line B's val selection on a CPU cluster: every configuration of step-1 design 2026-11-30
# (experiments/step1_designs.json) trained for both agents at step 1's length L*, on the first 10 val seeds of seeds.yaml
# at noise 0 and 0.2 on class sizes (8, 5, 4, 2, 1). One Slurm job per configuration: its 20 seed pairs and its 2
# baseline jobs as 22 local worker processes on 22 cores of one node, every job pinned to one node feature (one CPU
# type), so every val job carries one platform fingerprint.
#
# Where each setting comes from:
#   configurations  read from the design table, so val trains exactly what step 1 qualified, for both agents alike
#                   (CLAUDE.md, Protocol; arena/2026-11-28-step1-redesign-outcome.md, A1; the decoupled critic added by
#                   the owner, decisions/2026-11-28.md). A configuration step 1 flags as not qualified still trains here,
#                   at the same L*, and experiments/val_selection.py flags it in both agents' tables.
#   seeds, noise    10 val seeds (CLAUDE.md, Protocol); (8, 5, 4, 2, 1) at noise 0 and 0.2, primary metric the stochastic
#                   policy's expected failure rate (decisions/2026-11-26.md, "Toy claim design, fixed before any val data").
#   episodes        10 per policy, the count step 1 evaluated on, the same for every configuration and both agents.
#   checkpoints     the final agent only: --checkpoint-every is used only once a preregistration names checkpoint choice
#                   and an evaluator for intermediate checkpoints exists (arena/2026-11-24-operations-outcome.md, section 4).
#   one fingerprint a test launch is refused unless this platform's fingerprint equals its preregistration's
#                   `platform_fingerprint:` line (the one every val job carried), its training code equals the
#                   `val_commit:` line's, and every test job's own fingerprint equals the launch's (experiments/train_agent.py,
#                   check_test_fingerprint and train_and_evaluate). The driver runs inside the job, on the node, so the
#                   launch's fingerprint is the node's. So val and the test run on the node feature step 1's cluster
#                   reports ran on, with this virtual environment and ENV_LINE, and nothing is installed into the
#                   environment between val and test. Modal is not a val platform: its containers land on different
#                   CPUs and its image sets other arithmetic (ENV_LINE below).
#
# Run on the cluster's login node from a clone checked out at the val commit, with the virtual environment that ran
# step 1's cluster reports. Before any job is submitted it refuses unless: HEAD is the locked commit and the code
# (ocmdp/, experiments/, tools/, pyproject.toml, seeds.yaml) is clean; the training library is step 1's and only the
# line-B scripts and the step-1 and step-2 checks changed under experiments/ since (CHANGEABLE below), so L* qualifies
# for the val commit; step 1's stored printout is CONVERGED at the given L*; step 2's stored printout passed without
# asking to widen the fixed grid upward or downward, on all 19 step-1 configurations at that L* and nothing else
# (experiments/val_selection.py, check_step2); no val job at this L* was submitted before, by its submission records
# and by the queue; and today's ledger in the main checkout has room for every job.
#
# Every submission writes its record, never overwritten, before sbatch is called: val-<cell>-<L*>-attempt<k>.job in
# LOGS, holding the cell, L* and attempt and, once sbatch returns, the job id; attempt k logs to its own
# val-<cell>-<L*>-attempt<k>.out. A configuration is resubmitted (config) only after squeue lists none of its earlier
# jobs, sacct shows every one of them ended without completing (a completed job wrote its report), and no attempt's log
# holds a report. Inside a job, a training process that fails within its first 15 minutes, before training is under
# way, is started again after a random back-off, three attempts in all, as in tools/launch_step1_slurm.sh: many jobs
# importing torch at once from the shared file system occasionally fail to read a source file at start-up.
#
#   export OCMDP_SLURM_ACCOUNT=<allocation> OCMDP_SLURM_CONSTRAINT=<node feature> OCMDP_VENV=<virtual environment> \
#          OCMDP_LOCK=<val commit> OCMDP_STEP1_VERDICT=<step-1 checker printout> OCMDP_STEP2_VERDICT=<step-2 checker printout> \
#          OCMDP_STEP1_PROBE=<step-1 probe report> OCMDP_LEDGER_TODAY=<lines dated today in the main checkout's runs/ledger.txt>
#   bash tools/launch_val_selection.sh submit LSTAR PLATFORM HOURS     # one job per configuration, HOURS its time limit
#   bash tools/launch_val_selection.sh config LSTAR PLATFORM HOURS ID  # resubmit one configuration whose jobs all ended with no report
#   bash tools/launch_val_selection.sh select LSTAR                    # experiments/val_selection.py on the reports every attempt
#                                                                      # logged; it writes its printout under runs/val_selection/
#
# PLATFORM is the label the reports record and the preregistration's `platform:` line names; it decides nothing. Reports
# land in this clone's runs/train and are copied unchanged into the main checkout's runs/train, together with the
# selection printout. The ledger is the main checkout's runs/ledger.txt alone: this launcher writes none in the clone,
# and prints one ledger line per submitted job and the number of jobs submitted, which the operator appends there.
set -euo pipefail
set -o noclobber  # nothing under runs/ is rewritten
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
: "${OCMDP_VENV:?set the virtual environment}" "${OCMDP_LOCK:?set the locked commit}" "${OCMDP_STEP1_VERDICT:?set the step-1 checker printout}"
PY=$OCMDP_VENV/bin/python
PARTITION=${OCMDP_SLURM_PARTITION:-standard}
DESIGN=2026-11-30
STEP1_HEAD=runs/train/launches/step1_2026_11_30/head  # the record of the commit step 1 trained at
STEP1_COMMIT=c6cd08c759470cf08805bfe85e2b84aa5c294e43
LIBRARY=(ocmdp pyproject.toml seeds.yaml)  # the training library every run imports or reads besides experiments/
# The only paths under experiments/ that may differ from step 1's commit; every other change there, and any change to
# LIBRARY, is refused. L* carries over to the val commit because train_agent.py's two changes since leave training and
# a correct fingerprint as they were: training without a per-agent override was shown bit-identical to c6cd08c
# (tests/test_per_agent_overrides.py; decisions/2026-11-29.md), and the installed-package list, now scanned until two
# scans agree, reads as c6cd08c's on a correct read (tests/test_installed_distributions.py). check_dev_protocol.py and
# step1_designs.json implement the step-1 and step-2 checks, design 2026-11-30b's platform rule included; they and the
# other two scripts train nothing.
CHANGEABLE=(experiments/train_agent.py experiments/val_selection.py experiments/check_dev_protocol.py experiments/step1_designs.json experiments/score_line_b.py)
FIRST_VAL=$(grep -E '^val:' seeds.yaml | grep -oE '[0-9]+' | head -n 1)
SEEDS=$(seq "$FIRST_VAL" $((FIRST_VAL + 9)) | tr '\n' ' ')
SIGMAS="0.0 0.2"
EPISODES=10
WORKERS=22  # 2 noise levels x 10 seeds of pair jobs, and one baseline job per noise level
LOGS="$ROOT/slurm-logs"  # outside the code paths train_agent.py hashes
# The job environment of step 1's cluster reports (tools/launch_step1_slurm.sh): one thread per job, this clone's ocmdp,
# and no bytecode writes, which race on a shared parallel file system when many processes first import torch at once.
# The other variables of train_agent.FINGERPRINT_ENV are unset, as they were for step 1's cluster jobs, so none can reach
# a job from the submitting shell (sbatch exports it): Modal's image sets ATEN_CPU_CAPABILITY and MKL_CBWR
# (experiments/modal_backend.py, ARITHMETIC), and with them set the same seed initialises other weights than here.
ENV_LINE="unset ATEN_CPU_CAPABILITY MKL_CBWR CUBLAS_WORKSPACE_CONFIG PYTHONHASHSEED; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT"

usage() { echo "usage: $0 submit LSTAR PLATFORM HOURS | config LSTAR PLATFORM HOURS ID | select LSTAR" >&2; exit 64; }

cells() {  # id|condition|--set arguments of every configuration of the design, in its table's order, named as the step-1 launchers name them
  "$PY" - "$DESIGN" <<'EOF'
import json, sys
for cell in json.load(open("experiments/step1_designs.json", encoding="utf-8"))[sys.argv[1]]["cells"]:
    if cell["temperature"] == "fixed":
        name, settings = f"f{cell['alpha']:g}", f"temperature=fixed alpha={cell['alpha']:g}"
    else:
        name, settings = f"c{cell['target_fraction']:g}", f"temperature=auto target_fraction={cell['target_fraction']:g}"
    if cell.get("critic_entropy", 1.0) != 1.0:
        name, settings = f"{name}d", f"{settings} critic_entropy={cell['critic_entropy']:g}"
    print(f"{'n' if cell['condition'] == 'no-c' else ''}{name}|{cell['condition']}|{settings}")
EOF
}

require_locked_clean() {  # the selection refuses reports from uncommitted code or from more than one commit
  [ "$(git rev-parse HEAD)" = "$OCMDP_LOCK" ] || { echo "refused: HEAD is not the locked commit $OCMDP_LOCK" >&2; exit 2; }
  if ! git diff --quiet HEAD -- ocmdp experiments tools pyproject.toml seeds.yaml || \
     [ -n "$(git ls-files --others --exclude-standard -- ocmdp experiments tools)" ]; then
    echo "refused: uncommitted or untracked code under ocmdp/, experiments/ or tools/" >&2; exit 2
  fi
  [ "$(cat "$STEP1_HEAD" 2>/dev/null)" = "$STEP1_COMMIT" ] || { echo "refused: $STEP1_HEAD does not record step 1's commit $STEP1_COMMIT" >&2; exit 2; }
  git cat-file -e "$STEP1_COMMIT^{commit}" 2>/dev/null || { echo "refused: step 1's commit $STEP1_COMMIT is not in this clone" >&2; exit 2; }
  if ! git diff --quiet "$STEP1_COMMIT" HEAD -- "${LIBRARY[@]}"; then  # L* is qualified for step 1's training library only
    echo "refused: the training library (${LIBRARY[*]}) differs from step 1's commit $STEP1_COMMIT" >&2; exit 2
  fi
  local changed path
  changed=$(git diff --name-only "$STEP1_COMMIT" HEAD -- experiments)
  for path in $changed; do
    case " ${CHANGEABLE[*]} " in
      *" $path "*) ;;
      *) echo "refused: $path differs from step 1's commit $STEP1_COMMIT; under experiments/ only ${CHANGEABLE[*]} may" >&2; exit 2 ;;
    esac
  done
}

require_verdicts() {  # L*; val starts only once step 1 converged at that length and step 2 passed, without widening, on the 19 configurations at it
  : "${OCMDP_STEP2_VERDICT:?set the step-2 checker printout}"
  PYTHONPATH="$ROOT:$ROOT/experiments" "$PY" - "$OCMDP_STEP1_VERDICT" "$OCMDP_STEP2_VERDICT" "$1" <<'EOF' || exit 2
import sys
from val_selection import DESIGN, check_step2, checker_result, load_design, step1_result  # the val selection's own rules, read from one place
try:
    step1 = step1_result(open(sys.argv[1], encoding="utf-8").read())
    if step1["length"] != int(sys.argv[3]):
        raise ValueError(f"step 1 converged at L* = {step1['length']}, not {sys.argv[3]}")
    check_step2(checker_result(open(sys.argv[2], encoding="utf-8").read()), step1["length"], load_design(DESIGN))
except (KeyError, ValueError, OSError) as exc:
    sys.exit(f"refused: {exc}")
EOF
}

queued() {  # a job id, or -n and a job name: the ids squeue still lists for it, pending or running
  if [ "$1" = -n ]; then squeue -h -u "$USER" -n "$2" -o %i; else squeue -h -j "$1" -o %i 2>/dev/null || true; fi
}

require_ended_without_report() {  # cell id, L*: every earlier attempt left the queue, ended without completing, and logged no report
  local record id state waiting
  waiting=$(queued -n "val-$1-$2") || { echo "refused: squeue could not list the queue" >&2; exit 2; }
  [ -z "$waiting" ] || { echo "refused: a job of $1 at $2 is still pending or running" >&2; exit 2; }
  if grep -qs '^Report: ' "$LOGS/val-$1-$2"-attempt*.out; then  # a second report would make the selection refuse the set
    echo "refused: a job of $1 at $2 already wrote its report" >&2; exit 2
  fi
  for record in "$LOGS/val-$1-$2"-attempt*.job; do
    id=$(awk '$1 == "job" {print $2}' "$record")
    [ -n "$id" ] || continue  # sbatch returned no id, so nothing was queued under this attempt
    [ -z "$(queued "$id")" ] || { echo "refused: job $id of $1 at $2 is still pending or running" >&2; exit 2; }
    state=$(sacct -n -X -P -j "$id" -o State 2>/dev/null | head -n 1 | awk '{print $1}')
    case "$state" in
      FAILED|TIMEOUT|CANCELLED|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE) ;;
      *) echo "refused: job $id of $1 at $2 is in state '${state:-unknown to sacct}', not one that ended without completing" >&2; exit 2 ;;
    esac
  done
}

budget_allows() {  # number of jobs; the tier hook's daily cap, which the hook cannot enforce for commands run on the cluster
  local max used=${OCMDP_LEDGER_TODAY:-}  # today's count from the main checkout's ledger, since the clone keeps none
  [[ $used =~ ^[0-9]+$ ]] || { echo "refused: set OCMDP_LEDGER_TODAY to the number of lines dated today in the main checkout's runs/ledger.txt" >&2; exit 64; }
  max=$(grep -E 'max_training_runs:' budget.yaml | grep -oE '[0-9]+' | head -n 1)
  if [ $(( used + $1 )) -gt "${max:-0}" ]; then
    echo "refused: $1 jobs would pass today's budget of ${max:-0} runs ($used used)" >&2; exit 2
  fi
}

submit_one() {  # id, condition, --set arguments, length, platform, hours: the record, the job, then its ledger line for the main checkout
  local attempt=1 record job cmd
  while [ -e "$LOGS/val-$1-$4-attempt$attempt.job" ]; do attempt=$((attempt + 1)); done
  record="$LOGS/val-$1-$4-attempt$attempt.job"
  printf 'cell %s length %s attempt %s submitted %s\n' "$1" "$4" "$attempt" "$(date +%FT%T)" > "$record"  # noclobber: never overwritten
  cmd="$PY experiments/train_agent.py --tier val --condition $2 --platform $5 --backend local --workers $WORKERS --class-sizes 8 5 4 2 1 --sigmas $SIGMAS --seeds $SEEDS --quarters $4 --episodes $EPISODES --set $3 --out runs/train"
  job=$({ printf '%s\n' "#!/usr/bin/env bash" "#SBATCH --account=$OCMDP_SLURM_ACCOUNT" "#SBATCH --partition=$PARTITION" \
          "#SBATCH --constraint=$OCMDP_SLURM_CONSTRAINT" "#SBATCH --nodes=1" "#SBATCH --ntasks-per-node=1" "#SBATCH --cpus-per-task=$WORKERS" \
          "#SBATCH --time=$(($6 * 60))" "#SBATCH --job-name=val-$1-$4" "#SBATCH --output=$LOGS/val-$1-$4-attempt$attempt.out" "set -euo pipefail" "cd $ROOT" "$ENV_LINE"
        # a failure within the first 15 minutes, before training is under way, is started again (tools/launch_step1_slurm.sh)
        printf '%s\n' 'for attempt in 1 2 3; do' '  t0=$(date +%s)' "  $cmd && exit 0" \
          '  [ $(( $(date +%s) - t0 )) -lt 900 ] || exit 1' '  echo "start-up failure, retrying (attempt $attempt)" >&2' \
          '  sleep $(( 30 + RANDOM % 90 ))' 'done' 'exit 1'
      } | sbatch --parsable)
  printf 'job %s\n' "${job%%;*}" >> "$record"
  echo "$1 $4 attempt $attempt job ${job%%;*}"
  echo "ledger line: $(date +%FT%T)|val|"
}

case "${1:-}" in
  submit|config)
    action=$1; shift
    if [ "$action" = config ]; then [ $# -eq 4 ] || usage; else [ $# -eq 3 ] || usage; fi
    length=$1 platform=$2 hours=$3
    [[ $length =~ ^[1-9][0-9]*$ ]] || { echo "refused: L* is a whole number of decisions, got '$length'" >&2; exit 64; }
    [[ $platform =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "refused: the platform label takes lower-case letters, digits and dashes, got '$platform'" >&2; exit 64; }
    [[ $hours =~ ^[1-9][0-9]*$ ]] || { echo "refused: HOURS is a whole number of hours, got '$hours'" >&2; exit 64; }
    : "${OCMDP_SLURM_ACCOUNT:?set the allocation to charge}" "${OCMDP_SLURM_CONSTRAINT:?set the node feature of one CPU type}"
    require_locked_clean
    require_verdicts "$length"
    rows=$(cells)
    if [ "$action" = config ]; then
      rows=$(printf '%s\n' "$rows" | awk -F'|' -v id="$4" '$1 == id')
      [ -n "$rows" ] || { echo "refused: unknown configuration $4" >&2; exit 2; }
      compgen -G "$LOGS/val-$4-$length-attempt*.job" >/dev/null || { echo "refused: $4 at $length was never submitted; use submit" >&2; exit 2; }
      require_ended_without_report "$4" "$length"
    elif compgen -G "$LOGS/val-*-$length-attempt*" >/dev/null || compgen -G "$LOGS/val-*-$length.out" >/dev/null; then
      echo "refused: val jobs at $length were submitted before (records in $LOGS); resubmit one with config" >&2; exit 2
    else
      names=$(squeue -h -u "$USER" -o %j) || { echo "refused: squeue could not list the queue" >&2; exit 2; }
      if printf '%s\n' "$names" | grep -qx "val-.*-$length"; then
        echo "refused: val jobs at $length are in the queue; resubmit one with config once they have ended" >&2; exit 2
      fi
    fi
    budget_allows "$(printf '%s\n' "$rows" | wc -l | tr -d ' ')"
    mkdir -p "$LOGS"
    submitted=0
    while IFS='|' read -r id condition settings; do
      submit_one "$id" "$condition" "$settings" "$length" "$platform" "$hours"
      submitted=$((submitted + 1))
    done <<<"$rows"
    echo "$submitted val job(s) submitted: append the $submitted ledger line(s) above to the main checkout's runs/ledger.txt" ;;
  select)
    [ $# -eq 2 ] && [[ $2 =~ ^[1-9][0-9]*$ ]] || usage
    : "${OCMDP_STEP1_PROBE:?set the step-1 probe report}"
    require_locked_clean
    require_verdicts "$2"
    reports=$(grep -ho '^Report: \S*\.json' "$LOGS"/val-*-"$2"-attempt*.out | sed 's/^Report: //' | sort -u)  # every attempt's log
    # The selection writes its printout, also for a "not tested" result or a stop for the owner (exit 1), to
    # runs/val_selection/selection_<L*>.txt and refuses a second; a refused input set writes nothing.
    # shellcheck disable=SC2086
    PYTHONPATH="$ROOT" exec "$PY" experiments/val_selection.py --step1 "$OCMDP_STEP1_VERDICT" --step2 "$OCMDP_STEP2_VERDICT" \
      --probe "$OCMDP_STEP1_PROBE" --out runs/val_selection $reports ;;
  *) usage ;;
esac
