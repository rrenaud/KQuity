#!/bin/bash
# go.sh <arm> <k> <lam> <lr> <wd> <dropout> <hidden> <layers>  -> runs one trial, logs it, prints JSON + "VAL <v>"
cd /home/rrenaud/KQuity
arm=$1 k=$2 lam=$3 lr=$4 wd=$5 dr=$6 hid=$7 lay=$8
out=$(state_seq/scripts/run_trial.sh --arm $arm --lam $lam --lr $lr --wd $wd --dropout $dr --hidden $hid --layers $lay 2>/dev/null | tail -1)
echo "$out"
read st v <<<$(echo "$out" | ~/envs/pytorch/bin/python -c 'import json,sys
try: d=json.loads(sys.stdin.read())
except Exception: d={"status":"failed"}
st=d.get("status","failed"); print(st, round(d["val_logloss"],3) if st=="ok" else 700)')
B=state_seq/optuna/.best_$arm; best=$(cat $B 2>/dev/null || echo 9999)
best=$(~/envs/pytorch/bin/python -c "print(min($best,$v))"); echo $best > $B
echo "| $arm | $k | $lam | $lr | $wd | $dr | $hid | $lay | $st | $v | $best |" >> state_seq/optuna/trials_v2.md
n=$(( $(cat state_seq/optuna/.ndone 2>/dev/null || echo 0) + 1 )); echo $n > state_seq/optuna/.ndone
cw-job step $n --msg "$arm trial $k: val $v (best $best)" >/dev/null 2>&1
echo "VAL $st $v BEST $best"
