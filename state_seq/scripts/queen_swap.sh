#!/bin/bash
# Counterfactual queen swap among the top 30 KQTrueSkill queens with >= 200 side-games and queen in >= 2 tournaments: replay each of their
# games (their side) with their embedding replaced by each of the 30, through the all-games ids+ctx+time
# model, and compare the predicted next-action distributions (queen_swap.py).
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
/home/rrenaud/envs/pytorch/bin/python -u state_seq/queen_swap.py --run queens_all_skd --top 30 --min-tournaments 2 --batch-games 64 --per-game
