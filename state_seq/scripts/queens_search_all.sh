#!/bin/bash
# 1. Small hyperparameter search for queen_style (fold 0, 40% of its training games, 1 epoch, 16 GP trials,
#    scored on fold 0's early-stopping games only).
# 2. Best settings at full scale on fold 0 (ids vs anon, held-out test games), to compare with queens_v1.
# 3. One fit on all games with the best settings: the embedding map for clustering (runs/queens_all/emb_f-1.npz).
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
$P -u state_seq/queen_search.py --tag queens_search --trials 16 --n-init 6 --train-frac 0.4 --epochs 1
H=state_seq/runs/queens_search/search.json
$P -u state_seq/queen_style.py --tag queens_v2 --folds 0 --epochs 2 --hp-from $H
$P -u state_seq/queen_style.py --tag queens_all --folds -1 --configs ids --epochs 2 --hp-from $H
