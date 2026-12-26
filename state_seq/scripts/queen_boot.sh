#!/bin/bash
# Bootstrap intervals for the top-30 queen swap: refit the 30 queens' embeddings (rest frozen) on Poisson-resampled
# games, 20 replicates, and re-measure pair KL and predicted action mixes on 3000 fixed items (queen_boot.py).
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
/home/rrenaud/envs/pytorch/bin/python -u state_seq/queen_boot.py --stem swap_top30_t2 --reps 10 --epochs 2 --eval-items 3000
