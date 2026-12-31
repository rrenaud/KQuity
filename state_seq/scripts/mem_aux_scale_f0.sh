#!/bin/bash
# Do the GRU's aux losses still pay once it has cross-game history, and at what weight?
# Fold 0, seeds 0 and 1, tag mem_aux_scale. auxS = the current aux spec ne+in+end
# (next_event 0.3, intent_next 1, game_end 0.3) with every weight times S; control = win probability only.
#   1. current online recipe (seat session memory, per-player stat attention, online ridge pregame logit):
#      control, aux0.25, aux0.5, aux1, aux2, aux4
#   2. no cross-game history (no memory, rates or pregame): control, aux1, aux2
# usage: state_seq/scripts/mem_aux_scale_f0.sh [extra train_gru_fast args, e.g. --limit-games 2000]   (through gpuq)
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/home/rrenaud/envs/pytorch/bin/python
C=state_seq/cache_scale/queens
aux() { awk -v s=$1 'BEGIN{printf "next_event:%g+intent_next:%g+game_end:%g", 0.3*s, 1*s, 0.3*s}'; }
CFG1="control=,aux0.25=$(aux 0.25),aux0.5=$(aux 0.5),aux1=$(aux 1),aux2=$(aux 2),aux4=$(aux 4)"
CFG2="control=,aux1=$(aux 1),aux2=$(aux 2)"
echo "git $(git rev-parse HEAD) (+ uncommitted: $(git status --short | tr '\n' ' ')); start $(TZ=America/Los_Angeles date)"
echo "configs (history): $CFG1"
$P -u state_seq/train_gru_fast.py --cache $C --folds 0 --seeds 0,1 --configs "$CFG1" --memory seat --predict-cells 100000 \
  --tag mem_aux_scale --pregame oridge --rates attn "$@"
echo "configs (no history): $CFG2"
$P -u state_seq/train_gru_fast.py --cache $C --folds 0 --seeds 0,1 --configs "$CFG2" --predict-cells 100000 \
  --tag mem_aux_scale "$@"
echo "end $(TZ=America/Los_Angeles date)"
