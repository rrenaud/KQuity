#!/bin/bash
# CPU: build online inputs for each fold in turn, then queue that fold's GRU on gpuq at low priority.
# usage: state_seq/scripts/prep_and_queue_online.sh 1 2 3 4
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(cd .. && pwd)
for K in "$@"; do
  if ./scripts/prep_online.sh $K > logs/prep_online_f$K.log 2>&1; then
    gpuq submit --experiment state-seq-mem-pre --priority low --expected-minutes 20 \
      --description "online GRU fold $K (oridge, oridge_noteam), seed 0" --cwd "$ROOT" \
      -- /bin/bash "$ROOT/state_seq/scripts/mem_online_fold.sh" $K
  else
    echo "fold $K prep failed; see logs/prep_online_f$K.log"
  fi
done
