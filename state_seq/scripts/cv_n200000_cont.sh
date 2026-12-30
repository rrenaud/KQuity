#!/bin/bash
# Continue the cv_n200000 fold models (all ran their full ~2-epoch schedule without early stopping) for 2 more
# epochs: fresh AdamW, 100-step warmup to 0.5x the study lr, cosine to 0. Same pool, folds and configs.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
$P -u state_seq/cv_wp.py --cache state_seq/cache_scale/cv_n200000 --tag cv_n200000_cont --init-from cv_n200000 \
   --lr-mult 0.5 --warmup 100 --folds 0,1,2,3,4
