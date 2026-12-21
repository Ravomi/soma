#!/usr/bin/env bash
# NeurIPS experiment launcher. Run from anywhere; outputs go to out/neurips/<exp>/<tag>/.
#   experiments/neurips/run.sh <smoke|e1|e3|e4|e7> [tag]
# Environment overrides (space-separated lists):
#   PY       python interpreter (default: ~/.venvs/soma/bin/python, else .venv/bin/python)
#   JOBS     parallel CPU jobs (default 32); every job is single-threaded
#   SEEDS    backbone seeds (default 51..60, the confirmatory set)
#   UPDATES  training updates (default per experiment)
#   LRS      learning rates (default per experiment)
#   WIDTHS   E7 widths; state bytes = 16 x width for every mode
# A job whose JSONL already exists is skipped, so an interrupted run resumes.
set -euo pipefail
cd "$(dirname "$0")/../.."

exp=${1:?usage: run.sh <smoke|e1|e3|e4|e7> [tag]}
tag=${2:-$(date +%Y%m%d-%H%M%S)}
if [[ -z "${PY:-}" ]]; then
  if [[ -x ~/.venvs/soma/bin/python ]]; then PY=~/.venvs/soma/bin/python; else PY=.venv/bin/python; fi
fi
JOBS=${JOBS:-32}
SEEDS=${SEEDS:-$(seq -s ' ' 51 60)}
out=out/neurips/$exp/$tag
mkdir -p "$out/logs"

{
  echo "exp=$exp tag=$tag host=$(hostname) date=$(date -Iseconds)"
  echo "git=$(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
  echo "python=$PY torch=$("$PY" -c 'import torch; print(torch.__version__)')"
  echo "SEEDS=$SEEDS UPDATES=${UPDATES:-default} LRS=${LRS:-default} WIDTHS=${WIDTHS:-default} JOBS=$JOBS"
} > "$out/MANIFEST"

# Each line of the job list is: <job-name> <command...>
jobs_e1() {
  for u in ${UPDATES:-256 1024 4096}; do for lr in ${LRS:-0.001 0.003 0.01}; do
  for s in $SEEDS; do for m in binary four soft lstm gru; do
    echo "${m}_s${s}_u${u}_lr${lr} $PY -B benchmark_silent.py --modes $m --seeds $s --updates $u --lr $lr --ages 4 16 32 48 64 96 128"
  done; done; done; done
}
jobs_e3() {
  for u in ${UPDATES:-256}; do for lr in ${LRS:-0.003}; do for s in $SEEDS; do
    echo "readout_s${s}_u${u}_lr${lr} $PY -B -m experiments.neurips.e3_readout --mode binary --seeds $s --updates $u --lr $lr"
  done; done; done
}
jobs_e4() {
  for u in ${UPDATES:-256}; do for lr in ${LRS:-0.003}; do for s in $SEEDS; do
    for m in binary soft binary-noreset soft-noreset; do
      echo "factorial_${m}_s${s}_u${u}_lr${lr} $PY -B benchmark_silent.py --modes $m --seeds $s --updates $u --lr $lr --ages 4 16 32 48 64 96 128"
    done
    echo "geometry_s${s}_u${u}_lr${lr} $PY -B -m experiments.neurips.e4_geometry --mode binary --seeds $s --updates $u --lr $lr"
  done; done; done
}
jobs_e7() {
  for w in ${WIDTHS:-12 24 48 96 192}; do for u in ${UPDATES:-1024}; do for lr in ${LRS:-0.003}; do
  for s in $SEEDS; do for m in binary soft lstm gru ssm; do
    echo "${m}_w${w}_s${s}_u${u}_lr${lr} $PY -B benchmark_silent.py --modes $m --width $w --seeds $s --updates $u --lr $lr --ages 4 16 32 64 128"
  done; done; done; done; done
}
jobs_smoke() {
  # Seconds-long jobs that exercise every entry point; not evidence for anything.
  echo "silent $PY -B benchmark_silent.py --modes binary lstm --seeds 51 --updates 4 --ages 4 16"
  echo "silent_e7 $PY -B benchmark_silent.py --modes ssm binary-noreset --width 24 --seeds 51 --updates 4 --ages 4 16"
  echo "readout $PY -B -m experiments.neurips.e3_readout --mode binary --seeds 51 --updates 4 --smoke"
  echo "geometry $PY -B -m experiments.neurips.e4_geometry --mode binary --seeds 51 --updates 4 --smoke"
}

declare -F "jobs_$exp" > /dev/null || { echo "unknown experiment: $exp" >&2; exit 2; }
"jobs_$exp" > "$out/JOBS"
echo "$(wc -l < "$out/JOBS") jobs -> $out"

run_one() {
  local out=$1 name=$2; shift 2
  local f=$out/$name.jsonl
  [[ -s $f ]] && return 0
  if OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$@" > "$f.tmp" 2> "$out/logs/$name.log"; then
    mv "$f.tmp" "$f"
  else
    echo "FAILED $name (see $out/logs/$name.log)" >&2
    return 1
  fi
}
export -f run_one
status=0
xargs -P "$JOBS" -L 1 bash -c 'run_one "$0" "$@"' "$out" < "$out/JOBS" || status=$?
echo "finished status=$status $(ls "$out"/*.jsonl 2>/dev/null | wc -l)/$(wc -l < "$out/JOBS") jobs" | tee -a "$out/MANIFEST"
exit $status
