#!/bin/bash
# One GRU on every game (--folds full, nothing held out), the current recipe: aux1 (ne+in+end), seat session memory,
# per-player stat attention, online ridge pregame logit (oridge), seed 0, 2 epochs, early stopping on the usual 10% of
# games. Inputs: scripts/prep_online.sh 5 (player_rates_online_f5, online_ridge_online_f5, pregame_online_f5).
# Writes runs/mem_full/aux1@seat@pre-oridge@rates-attn@online@role_full_s0.{pt,json,npz}.
# usage: state_seq/scripts/mem_full.sh [extra train_gru_fast args]   (through gpuq)
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/home/rrenaud/envs/pytorch/bin/python
C=state_seq/cache_scale/queens
echo "git $(git rev-parse HEAD) (+ uncommitted: $(git status --short | tr '\n' ' ')); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/train_gru_fast.py --cache $C --folds full --seeds 0 --configs "aux1=next_event:0.3+intent_next:1+game_end:0.3" \
  --memory seat --predict-cells 100000 --tag mem_full --pregame oridge --rates attn "$@"
echo "end $(TZ=America/Los_Angeles date)"
