#!/bin/bash
# Per-player intent auxiliaries (build_intents.py) vs the next-event auxiliary on the WP GRUs.
# Stage 0 (quick feedback, ~30 min): 2b only, seed 0, fixed lambdas, half-length schedule, 1,500 val games
#   (cache q25k = all 25K train games), then frozen-representation probes.
# Stage 1: 2K smoke. Stage 2: the full 25K sweep; its lambda=0 controls and next-event runs are reused from
#   ne_n25000_step2 (symlinked into the run dir).
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
$P -u state_seq/next_event.py step2 --cache state_seq/cache_scale/q25k --tag quick_q25k --arms 2b \
   --aux-kinds next_event,intent_next,intent_win,intent_end --lambdas 0.1 --intent-lambdas 0.3 --seeds 0 \
   --wp-study state_seq/runs/quick_study_2b_half.json
$P -u state_seq/probe_reps.py --cache state_seq/cache_scale/q25k --tag quick_q25k --train-games 4000 --val-games 1500
$P -u state_seq/next_event.py step2 --cache state_seq/cache_scale/n2000 --tag intent_smoke --arms 2b \
   --aux-kinds intent_next,intent_win,intent_end --intent-lambdas 0.3 --seeds 0 --wp-study state_seq/runs/scale_n2000_std_gru/study.json
$P -u state_seq/next_event.py step2 --cache state_seq/cache_scale/n25000 --tag intent_n25000_step2 --arms 2a,2b \
   --aux-kinds next_event,intent_next,intent_win,intent_end --lambdas 0.03,0.1,0.3 --intent-lambdas 0.1,0.3,1.0 --seeds 0,1,2
