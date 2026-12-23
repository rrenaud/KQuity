#!/bin/bash
# Composed auxiliaries (next event + intents) and two new auxiliary targets on the 25K WP GRUs:
#   rates  next-minute per-player counts (berries, queen / warrior / drone kills, deaths)
#   snail  next-minute snail displacement (its own head and lambda)
#   heat   next-10 s event counts per screen cell (combat, everything positioned)
# The run dir reuses the controls and single-aux runs of intent_n25000_step2 (symlinks); compositions take each
# part's lambda from that sweep.
# Stage A (quick, ~2.5 h): seed 0, rates / snail / heat at lambda 1; report + probes (results_aux2_n25000_quick*.txt).
# Stage B: rates / snail / heat lambda sweep 0.3,1,3 and 3 seeds for everything; final report + probes.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
S=state_seq
KINDS=next_event+intent_next,next_event+intent_end,rates,snail,heat
COMMON="--cache $S/cache_scale/n25000 --tag aux2_n25000 --arms 2b,2a --aux-kinds $KINDS --compose-from intent_n25000_step2"
$P -u $S/next_event.py step2 $COMMON --rate-lambdas 1 --seeds 0
$P -u $S/probe_reps.py --cache $S/cache_scale/n25000 --tag aux2_n25000 --train-games 4000 --val-games 2000
cp $S/results_aux2_n25000.txt $S/results_aux2_n25000_quick.txt
cp $S/results_probe_aux2_n25000.txt $S/results_probe_aux2_n25000_quick.txt
rm -f $S/runs/aux2_n25000/probe.json
$P -u $S/next_event.py step2 $COMMON --rate-lambdas 0.3,1,3 --seeds 0,1,2
$P -u $S/probe_reps.py --cache $S/cache_scale/n25000 --tag aux2_n25000
