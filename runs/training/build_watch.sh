#!/bin/bash
# Pulls each seed of the build-f3b20fb1 training run (remote/train_build.sh) home as its box finishes: the val + test
# predictions into runs/benchmark/predictions/rfdetr_build_s<seed>_all, the checkpoint, metrics and logs into
# runs/training/remote_out/build_f3b20fb1/s<seed>. Then scores both (build_eval.py -> build_results.txt). Boxes stop
# themselves 30 minutes after they finish; this script stops and terminates nothing. Safe to rerun.
#
#     runs/training/build_watch.sh "1 <ip>" "2 <ip>"
set -u
DS=/Users/user/Documents/code/petey-dataset; T=$DS/runs/training; K=~/.ssh/benchmark-m4.pem
LOG=$T/build_watch.log
for spec in "$@"; do
  set -- $spec; s=$1; ip=$2
  until ssh -n -o ConnectTimeout=10 -o BatchMode=yes -i $K ubuntu@$ip "grep -q 'predict-done seed $s' /data/out/train_build.log" 2>/dev/null; do sleep 120; done
  mkdir -p $T/remote_out/build_f3b20fb1/s$s $DS/runs/benchmark/predictions/rfdetr_build_s${s}_all
  rsync -a -e "ssh -i $K" ubuntu@$ip:/data/out_build_s$s/ours/checkpoint_best_total.pth ubuntu@$ip:/data/out_build_s$s/ours/run.json \
    ubuntu@$ip:/data/out_build_s$s/ours/metrics.csv ubuntu@$ip:/data/out/train_build_s$s.log ubuntu@$ip:/data/out/predict_build_s$s.log \
    $T/remote_out/build_f3b20fb1/s$s/
  rsync -a -e "ssh -i $K" ubuntu@$ip:/data/out/predictions/rfdetr_build_s${s}_all/ $DS/runs/benchmark/predictions/rfdetr_build_s${s}_all/
  echo "pulled seed $s $(date)" >> $LOG
done
cd $DS && venv/bin/python runs/training/build_eval.py > $T/build_results.txt 2>&1
echo "all-done $(date)" >> $LOG
