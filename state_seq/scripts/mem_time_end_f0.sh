#!/bin/bash
# Time-to-end auxiliary for the online GRU, fold 0, seeds 0 and 1: the mem_online recipe (seat memory, seat attention,
# online ridge pregame logit with team terms) with no time head, with time_end (one distribution of the time left), and
# with time_end_win (one per winner, only the actual winner's scored). Weight 0.3, as game_end.
# usage: state_seq/scripts/mem_time_end_f0.sh [extra train_gru_fast args, e.g. --limit-games 2000]   (through gpuq)
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/home/rrenaud/envs/pytorch/bin/python
C=state_seq/cache_scale/queens
B='next_event:0.3+intent_next:1+game_end:0.3'
CFG="ne+in+end=$B,ne+in+end+te=$B+time_end:0.3,ne+in+end+tw=$B+time_end_win:0.3"
echo "git $(git rev-parse HEAD) (+ uncommitted: $(git status --short | tr '\n' ' ')); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/train_gru_fast.py --cache $C --folds 0 --seeds 0,1 --configs "$CFG" --memory seat --predict-cells 100000 \
  --tag mem_time_end --pregame oridge --rates attn "$@"
echo "end $(TZ=America/Los_Angeles date)"
