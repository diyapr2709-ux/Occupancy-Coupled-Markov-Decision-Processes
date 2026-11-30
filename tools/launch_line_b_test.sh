#!/usr/bin/env bash
# Slurm launch of one experiments/train_agent.py run from a node-local copy of the val environment, for line B's test arms.
#
# The shared file system's transient metadata faults change a process's distributions_sha256 and fail source reads
# (decisions/2026-11-29.md). A test job whose fingerprint differs from its launch's raises (train_agent.py, strict), so a
# test arm runs with no read of package metadata or code from the shared file system. The job unpacks the archive of the
# val virtual environment and interpreter (packed once on the login node, checked against its SHA-256 file) onto the
# node's local disk, points the copy's venv at its own interpreter, clones this checkout onto the local disk at HEAD,
# and runs train_agent.py there. train_agent.py itself refuses a test launch whose platform fingerprint is not the
# preregistration's, before any launch record is written, so a copy that differed would spend nothing. Launch records
# at least a minute old are copied back into this checkout every minute, and every report and record on exit, never
# overwriting. The node-local copy is removed only when every file it holds under runs/train equals its copy here by
# SHA-256; otherwise it is kept and the job's output says where.
#
# Run on the cluster's login node from a clone at the frozen commit, code clean, holding approvals/<slug>.ok:
#
#   export OCMDP_ENV_ARCHIVE=<archive of uv-python and venv312> OCMDP_ENV_BASE=<directory the archive was packed from> \
#          OCMDP_SLURM_ACCOUNT=<allocation> OCMDP_SLURM_CONSTRAINT=<node feature>
#   bash tools/launch_line_b_test.sh submit PREREG HOURS -- <train_agent.py arguments without --prereg, --platform, --workers, --out>
#
# PREREG is the preregistration file for a test-tier run, or "none" for a dev-tier check of the launcher itself. The
# workers are 2n + 2 for n seeds (a pair job per seed and noise level, one baseline job per noise level, two noise
# levels). The submission prints the job id; its record, never overwritten, is slurm-logs/<name>.job.
set -euo pipefail
set -o noclobber
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
refuse() { echo "refused: $*" >&2; exit 2; }
usage() { sed -n '13,17p' "$0" >&2; exit 64; }

[ "${1:-}" = submit ] || usage
[ $# -ge 4 ] || usage
PREREG=$2 HOURS=$3
shift 3
[ "$1" = -- ] || usage
shift
: "${OCMDP_ENV_ARCHIVE:?set the environment archive}" "${OCMDP_ENV_BASE:?set the directory the archive was packed from}"
: "${OCMDP_SLURM_ACCOUNT:?set the allocation}" "${OCMDP_SLURM_CONSTRAINT:?set the node feature}"
[[ $HOURS =~ ^[1-9][0-9]*$ ]] || refuse "HOURS is a whole number of hours, got '$HOURS'"
[ -f "$OCMDP_ENV_ARCHIVE" ] && [ -f "$OCMDP_ENV_ARCHIVE.sha256" ] || refuse "no archive $OCMDP_ENV_ARCHIVE with its .sha256 beside it"
git diff --quiet HEAD -- ocmdp experiments pyproject.toml seeds.yaml && [ -z "$(git ls-files --others --exclude-standard -- ocmdp experiments)" ] \
  || refuse "the code in this checkout differs from HEAD"
for a in "$@"; do case $a in --prereg|--platform|--workers|--out|--backend|--seeds-file) refuse "$a is set by this launcher" ;; esac; done

tier=$(printf '%s\n' "$@" | awk 'prev == "--tier" {print; exit} {prev = $0}')
n=$(printf '%s\n' "$@" | awk 'prev == "--seeds" || inside {if ($0 ~ /^--/) exit; inside = 1; count++} {prev = $0} END {print count + 0}')
[ "$n" -ge 1 ] || refuse "pass --seeds explicitly"
extra=()
if [ "$tier" = test ]; then
  [ "$PREREG" != none ] || refuse "a test-tier run needs its preregistration"
  git ls-files --error-unmatch "$PREREG" >/dev/null 2>&1 && git diff --quiet HEAD -- "$PREREG" || refuse "$PREREG is not committed and unmodified"
  slug=$(basename "$PREREG" .yaml)
  [ -f "approvals/$slug.ok" ] || refuse "approvals/$slug.ok does not exist; only the project owner creates it"
  extra=(--prereg "$PREREG")
  name="test-$slug"
else
  [ "$PREREG" = none ] || refuse "PREREG is for the test tier; pass none"
  name="launcher-check-$tier-$(date +%Y%m%d%H%M%S)"
fi
workers=$((2 * n + 2))
head=$(git rev-parse HEAD)
logs="$ROOT/slurm-logs"
mkdir -p "$logs"
record="$logs/$name.job"
printf 'name %s head %s submitted %s\n' "$name" "$head" "$(date +%FT%T)" > "$record"  # noclobber: one record per launch

python_rel=$(cd "$OCMDP_ENV_BASE" && readlink venv312/bin/python | sed "s#^$OCMDP_ENV_BASE/##")
args=$(printf '%q ' "$@" "${extra[@]}" --platform hpc-a --workers "$workers" --backend local --out runs/train)
job=$({ cat <<EOF
#!/usr/bin/env bash
#SBATCH --account=$OCMDP_SLURM_ACCOUNT
#SBATCH --partition=${OCMDP_SLURM_PARTITION:-standard}
#SBATCH --constraint=$OCMDP_SLURM_CONSTRAINT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=$workers
#SBATCH --time=$((HOURS * 60))
#SBATCH --job-name=$name
#SBATCH --output=$logs/$name.out
set -euo pipefail
L=/tmp/ocmdp-\$SLURM_JOB_ID
copy_back() {  # copy every report and record back, never overwriting; succeed only if each copy equals its source
  local ok=0 rel t
  mkdir -p "$ROOT/runs/train/launches"
  for rel in \$(git -C "\$L/repo" ls-files --others -- runs/train); do  # what this job wrote, plus the records it was given
    t="$ROOT/\$rel"
    mkdir -p "\$(dirname "\$t")" || ok=1  # checkpoints sit in per-report folders the shared checkout does not have yet
    [ -e "\$t" ] || cp "\$L/repo/\$rel" "\$t" || ok=1
    [ "\$(sha256sum < "\$L/repo/\$rel")" = "\$(sha256sum < "\$t" 2>/dev/null)" ] || { echo "NOT COPIED: \$t differs from its node-local source" >&2; ok=1; }
  done
  return \$ok
}
copier=""
finish() {
  [ -z "\$copier" ] || kill "\$copier" 2>/dev/null || true
  if copy_back; then echo "copied back and verified; removing \$L"; rm -rf "\$L"
  else echo "KEPT \$L on \$(hostname): a copy back failed; recover it from the node before it is cleaned" >&2; fi
}
trap finish EXIT
(cd "$(dirname "$OCMDP_ENV_ARCHIVE")" && sha256sum -c --quiet "$(basename "$OCMDP_ENV_ARCHIVE").sha256")
mkdir "\$L"
tar xf "$OCMDP_ENV_ARCHIVE" -C "\$L"
sed -i "s#$OCMDP_ENV_BASE/uv-python#\$L/uv-python#" "\$L/venv312/pyvenv.cfg"
ln -sfn "\$L/$python_rel" "\$L/venv312/bin/python"
git clone -q --no-hardlinks "$ROOT" "\$L/repo"
git -C "\$L/repo" checkout -q --detach $head
for f in "$ROOT"/approvals/*.ok; do [ -e "\$f" ] && cp -n "\$f" "\$L/repo/approvals/" 2>/dev/null || true; done
for d in "$ROOT"/runs/*/launches; do t="\$L/repo/\${d#$ROOT/}"; mkdir -p "\$t"; cp -n "\$d"/*.json "\$t"/ 2>/dev/null || true; done
(while sleep 60; do find "\$L/repo/runs/train/launches" -name 'train_*.json' -mmin +1 -exec cp -n {} "$ROOT/runs/train/launches/" \; 2>/dev/null || true; done) &
copier=\$!
cd "\$L/repo"
unset ATEN_CPU_CAPABILITY MKL_CBWR CUBLAS_WORKSPACE_CONFIG PYTHONHASHSEED OCMDP_CANARY
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="\$L/repo"
"\$L/venv312/bin/python" experiments/train_agent.py $args
EOF
} | sbatch --parsable)
printf 'job %s\n' "${job%%;*}" >> "$record"
echo "$name job ${job%%;*}, $workers workers, from HEAD $head"
