#!/bin/bash
# CatBoost aux-objective experiments, 2026-12-30 (CPU, 4 jobs x 8 threads). One line per job: <log name> <args>.
cd "$(dirname "$0")/.."
PY=~/envs/kquity/bin/python
jobs() {
cat <<J
soon30_f0_s0      --fold 0 --seed 0 --arms oridge_sess --objectives end6t30 --tag soon30
soon15_45_f0_s0   --fold 0 --seed 0 --arms oridge_sess --objectives end6t15_45 --tag soon15_45
end6_f1_s0        --fold 1 --seed 0 --arms oridge_sess --objectives binary,end6 --tag end6
end6_f2_s0        --fold 2 --seed 0 --arms oridge_sess --objectives binary,end6 --tag end6
end6_f3_s0        --fold 3 --seed 0 --arms oridge_sess --objectives binary,end6 --tag end6
end6_f4_s0        --fold 4 --seed 0 --arms oridge_sess --objectives binary,end6 --tag end6
k003_f0_s0        --fold 0 --seed 0 --arms oridge_sess --objectives binary,end6 --keep 0.03 --tag k003
k003_f0_s1        --fold 0 --seed 1 --arms oridge_sess --objectives binary,end6 --keep 0.03 --tag k003
k003_f0_s2        --fold 0 --seed 2 --arms oridge_sess --objectives binary,end6 --keep 0.03 --tag k003
J
}
jobs | xargs -P 4 -L 1 bash -c 'n=$0; shift 0; echo "$(TZ=America/Los_Angeles date +%T) start $n"; '"$PY"' catboost_online.py "$@" --threads 8 > logs/catboost_online_$n.log 2>&1; echo "$(TZ=America/Los_Angeles date +%T) done $n exit $?"'
