#!/bin/bash
# 5-fold CV of the GRU's aux heads on the current online recipe (seat session memory, per-player stat attention, online
# ridge pregame logit): control (win probability only) vs aux1 (ne+in+end: next_event 0.3, intent_next 1,
# game_end 0.3), seeds 0 and 1, 2 epochs, tag mem_aux_cv. Fold 0 is runs/mem_aux_scale (same recipe, seeds and code).
# Folds 1-4 need scripts/prep_online.sh K first (player_rates_online_fK, pregame_online_fK; done 2026-12-29).
# usage: state_seq/scripts/mem_aux_cv.sh [folds, default 1,2,3,4] [extra train_gru_fast args]   (through gpuq)
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/home/rrenaud/envs/pytorch/bin/python
C=state_seq/cache_scale/queens
FOLDS=${1:-1,2,3,4}; shift || true
CFG="control=,aux1=next_event:0.3+intent_next:1+game_end:0.3"
echo "git $(git rev-parse HEAD) (+ uncommitted: $(git status --short | tr '\n' ' ')); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/train_gru_fast.py --cache $C --folds $FOLDS --seeds 0,1 --configs "$CFG" --memory seat --predict-cells 100000 \
  --tag mem_aux_cv --pregame oridge --rates attn "$@"
echo "end $(TZ=America/Los_Angeles date)"
