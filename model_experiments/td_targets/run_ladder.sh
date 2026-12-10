#!/usr/bin/env bash
# Doubling ladder v2: TD (recalibrated V, 15 s half-life) vs outcome-label
# baseline, with capacity scaled to data size from capacity_vs_data.json's
# fitted (leaves, trees) schedule -- the same capacity for both arms.
#
#   run_ladder.sh main    seed 0, n = 5k ... 160k
#   run_ladder.sh seeds   seeds 1-2, n = 5k ... 40k
#
# Waits for the schedule to exist, and before each rung waits until enough
# memory is free (shared machine), instead of risking an OOM kill.
# Each run trains its own baseline; --save-preds lets ladder_report.py pair
# TD(n) against base(2n) per game on the shared holdouts.
set -euo pipefail
cd "$(dirname "$0")/../.."
LANE=${1:-main}
PY=~/envs/kquity/bin/python
THREADS=${THREADS:-16}
OUT=${OUT:-model_experiments/td_targets/ladder_v2}
SCHED=${SCHED:-model_experiments/td_targets/capacity_vs_data.json}
mkdir -p "$OUT"

until $PY -c "import json,sys; sys.exit(0 if 'schedule' in json.load(open('$SCHED')) else 1)" 2>/dev/null; do
  echo "waiting for capacity schedule ($(date +%H:%M))"; sleep 120
done

cap() {  # n -> "leaves trees" from the schedule (nearest scheduled size)
  $PY -c "
import json; s=json.load(open('$SCHED'))['schedule']['rows']
r=min(s, key=lambda r: abs(r['n']-$1)); print(r['leaves'], r['trees'])"
}

wait_mem() {  # n -> block until MemAvailable >= ~ (n/160k)*34 GB + 6 GB
  local need_gb=$(( $1 * 34 / 160000 + 6 ))
  while true; do
    local avail_gb=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1048576 ))
    [ "$avail_gb" -ge "$need_gb" ] && return 0
    echo "n=$1 needs ~${need_gb}G, ${avail_gb}G available; waiting ($(date +%H:%M))"
    sleep 300
  done
}

if [ "$LANE" = smoke ]; then
  RUNS=("1000 0" "2000 0")
elif [ "$LANE" = main ]; then
  RUNS=("5000 0" "10000 0" "20000 0" "40000 0" "80000 0" "160000 0")
else
  RUNS=("5000 1" "10000 1" "20000 1" "40000 1" "5000 2" "10000 2" "20000 2" "40000 2")
fi
units=0
for run in "${RUNS[@]}"; do
  read -r n s <<<"$run"
  read -r L T < <(cap "$n")
  wait_mem "$n"
  echo "=== n=$n seed=$s leaves=$L trees=$T $(date)"
  CW_JOB_PROGRESS= $PY model_experiments/td_targets/td_experiment.py \
    --n-games "$n" --seed "$s" --bagging --recal-v --half-lives 15 --rounds 2 \
    --num-leaves "$L" --num-trees "$T" --threads "$THREADS" --save-preds \
    --out "$OUT/results_n${n}_s${s}.json" ${EXTRA_ARGS:-}
  units=$((units + n / 5000))
  command -v cw-job >/dev/null && cw-job step "$units" --msg "n=$n seed=$s done" || true
done
echo "LADDER $LANE DONE $(date)"
