#!/bin/bash
# 5-fold CV (game_id % 5) of the plain WP GRU (2a) on the pooled 200K quality-filtered games + val + both
# tournament splits (build_cv_pool.py -> cache_scale/cv_n200000): WP only vs WP + next_event + intent_next +
# game_end. Hyperparameters: the 25K 2a search (no 2a search exists at 200K). Resumable: finished folds are kept.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
$P -u state_seq/cv_wp.py --cache state_seq/cache_scale/cv_n200000 --tag cv_n200000 --folds 0,1,2,3,4
