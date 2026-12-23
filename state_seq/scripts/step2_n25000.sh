#!/bin/bash
# Step 2 of NEXT_EVENT_PLAN.md: a 2K smoke of next_event.py step2, then the 25K run (2b, 2a; lambda sweep + 3 seeds).
set -euo pipefail
cd /home/rrenaud/KQuity
P=/home/rrenaud/envs/pytorch/bin/python
$P -u state_seq/next_event.py step2 --cache state_seq/cache_scale/n2000 --tag ne_smoke2 --arms 2b --lambdas 0.1 \
   --seeds 0 --wp-study state_seq/runs/scale_n2000_std_gru/study.json
$P -u state_seq/next_event.py step2 --cache state_seq/cache_scale/n25000 --tag ne_n25000_step2 --arms 2b,2a \
   --lambdas 0.03,0.1,0.3 --seeds 0,1,2
