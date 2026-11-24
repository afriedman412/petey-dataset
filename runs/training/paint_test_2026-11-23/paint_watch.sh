#!/bin/bash
# At home: pulls each arm of the painting test from petey-probe as it finishes (predictions into
# runs/benchmark/predictions/rfdetr_<arm>_s<seed>_all; checkpoint, metrics and logs into
# runs/training/remote_out/paint_test/<arm>_s<seed>), then scores (paint_eval.py -> results.txt). The box stops
# itself; this script stops and terminates nothing. Safe to rerun.
#
#     runs/training/paint_test_2026-11-23/paint_watch.sh <petey-probe ip> [seed=1]
set -u
DS=/Users/user/Documents/code/petey-dataset; H=$DS/runs/training/paint_test_2026-11-23; K=~/.ssh/benchmark-m4.pem
ip=$1; s=${2:-1}; LOG=$H/watch.log
for arm in paint_on paint_off; do
  until ssh -n -o ConnectTimeout=10 -o BatchMode=yes -i $K ubuntu@$ip "grep -q 'predict-done $arm' /data/pt/box.log" 2>/dev/null; do
    ssh -n -o ConnectTimeout=10 -o BatchMode=yes -i $K ubuntu@$ip "grep -q FAILED /data/pt/box.log" 2>/dev/null && { echo "box FAILED $(date)" >> $LOG; exit 1; }
    sleep 120
  done
  o=$DS/runs/training/remote_out/paint_test/${arm}_s$s; mkdir -p $o $DS/runs/benchmark/predictions/rfdetr_${arm}_s${s}_all
  rsync -a -e "ssh -i $K" ubuntu@$ip:/data/pt/out_s$s/$arm/checkpoint_best_total.pth ubuntu@$ip:/data/pt/out_s$s/$arm/run.json \
    ubuntu@$ip:/data/pt/out_s$s/$arm/metrics.csv ubuntu@$ip:/data/pt/train_${arm}_s$s.log ubuntu@$ip:/data/pt/predict_${arm}_s$s.log $o/
  rsync -a -e "ssh -i $K" ubuntu@$ip:/data/pt/out/predictions/rfdetr_${arm}_s${s}_all/ $DS/runs/benchmark/predictions/rfdetr_${arm}_s${s}_all/
  echo "pulled $arm s$s $(date)" >> $LOG
done
rsync -a -e "ssh -i $K" ubuntu@$ip:/data/pt/render.log ubuntu@$ip:/data/pt/build/paint_test.json $H/ 2>/dev/null
cd $DS && PYTHONPATH=. venv/bin/python $H/paint_eval.py --seeds $s > $H/results.txt 2>&1
echo "all-done $(date)" >> $LOG
