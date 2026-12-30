#!/bin/bash
# GRU with online inputs, fold 0 (every player-, team- and session-indexed input from earlier visible games only):
# seat memory, seat attention over player rates, and the online ridge pregame logit (with and without its team terms).
# Inputs: scripts/prep_online.sh 0 (CPU). Arms: oridge, oridge_noteam.
# usage: state_seq/scripts/mem_online_f0.sh   (through gpuq)
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/home/rrenaud/envs/pytorch/bin/python
C=state_seq/cache_scale/queens
CFG='ne+in+end=next_event:0.3+intent_next:1+game_end:0.3'
echo "git $(git rev-parse HEAD) (+ uncommitted: $(git status --short | tr '\n' ' ')); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/train_gru_fast.py --cache $C --folds 0 --configs $CFG --memory seat --predict-cells 100000 \
  --tag mem_pre_queens --pregame oridge,oridge_noteam --rates attn
echo "end $(TZ=America/Los_Angeles date)"
