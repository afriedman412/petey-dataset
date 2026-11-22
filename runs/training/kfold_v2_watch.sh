#!/bin/bash
# Pulls each fold of the manual-only k-fold (remote/kfold_v2.sh) home as its box finishes: the held-out + valid
# predictions into runs/benchmark/predictions/rfdetr_kfold_v2_fold<k>_all, the checkpoint, metrics and run record into
# runs/training/remote_out/kfold_v2/fold<k>. Then scores all five (kfold_v2_eval.py -> kfold_v2_results.txt). Boxes
# stop themselves 30 minutes after they finish; this script stops and terminates nothing. Safe to rerun.
#
#     runs/training/kfold_v2_watch.sh <boxes file: "k instance private public" a line>
set -u
DS=/Users/user/Documents/code/petey-dataset; T=$DS/runs/training; K=~/.ssh/benchmark-m4.pem
LOG=$T/kfold_v2_watch.log
while read k id priv pub; do
  until ssh -n -o ConnectTimeout=10 -o BatchMode=yes -i $K ubuntu@$pub "grep -q 'predict-done fold $k' /data/out/kfold_v2.log" 2>/dev/null; do sleep 120; done
  mkdir -p $T/remote_out/kfold_v2/fold$k $DS/runs/benchmark/predictions/rfdetr_kfold_v2_fold${k}_all
  rsync -a -e "ssh -i $K" ubuntu@$pub:/data/out_kfold_v2/fold$k/checkpoint_best_total.pth ubuntu@$pub:/data/out_kfold_v2/fold$k/run.json \
    ubuntu@$pub:/data/out_kfold_v2/fold$k/metrics.csv ubuntu@$pub:/data/out/train_kfold_v2_fold$k.log ubuntu@$pub:/data/out/predict_kfold_v2_fold$k.log \
    $T/remote_out/kfold_v2/fold$k/
  rsync -a -e "ssh -i $K" ubuntu@$pub:/data/out/predictions/rfdetr_kfold_v2_fold${k}_all/ $DS/runs/benchmark/predictions/rfdetr_kfold_v2_fold${k}_all/
  echo "pulled fold $k $(date)" >> $LOG
done < "$1"
cd $DS && venv/bin/python runs/training/kfold_v2_eval.py > $T/kfold_v2_results.txt 2>&1
echo "all-done $(date)" >> $LOG
