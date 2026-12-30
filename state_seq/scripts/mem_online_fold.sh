#!/bin/bash
# GRU with online inputs for fold K: the mem_online_f0.sh recipe (seat memory, seat attention over player rates,
# online ridge pregame logit with and without its team terms) on any fold.
# Inputs: scripts/prep_online.sh K (CPU).
# usage: state_seq/scripts/mem_online_fold.sh K   (through gpuq)
set -euo pipefail
cd "$(dirname "$0")/../.."
K=${1:?fold}
P=/home/rrenaud/envs/pytorch/bin/python
C=state_seq/cache_scale/queens
CFG='ne+in+end=next_event:0.3+intent_next:1+game_end:0.3'
echo "fold $K git $(git rev-parse HEAD) (+ uncommitted: $(git status --short | tr '\n' ' ')); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/train_gru_fast.py --cache $C --folds $K --configs $CFG --memory seat --predict-cells 100000 \
  --tag mem_pre_queens --pregame oridge,oridge_noteam --rates attn
echo "end $(TZ=America/Los_Angeles date)"
