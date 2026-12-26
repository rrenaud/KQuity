#!/bin/bash
# Behavioral axes of the queen embedding (queen_style_axes.py phase 2): Fisher metric G of the all-games
# queens_all_skd ids+ctx+time model by forward-mode AD. 1. smoke test on 50 games (end to end); 2. full run, 3000 games.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
$P -u -W ignore state_seq/queen_style_axes.py --phase 2 --max-games 50 --perms 1000
$P -u -W ignore state_seq/queen_style_axes.py --phase 2 --sample-games 3000
