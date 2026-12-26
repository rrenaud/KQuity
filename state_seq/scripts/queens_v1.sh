#!/bin/bash
# Per-queen style, first look: fold 0 of queen_style.py on the queen cache (60 CatBoost-60 inputs, column 51
# lagged), init from the cv_n200000_cont fold-0 GRU, 2 epochs; queen embeddings (ids) vs no identity (anon).
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
/home/rrenaud/envs/pytorch/bin/python -u state_seq/queen_style.py --tag queens_v1 --folds 0 --epochs 2
