#!/bin/bash
# One fold of the manual-only k-fold on training set v2 (Andrew, 2026-11-22: "run a k=5 test now with the last gen
# splits ... get a look at the CI"). Folds from coco_folds.py with TRAINING_SET=v2 (every manual form, test side
# included, format groups of split v2 kept whole). Recipe = the 2026-11-21 "none" pilot (COCO start, 1120 px, 15
# passes, no damage, seed 1). Predicts the fold's held-out key pages and its valid forms' key pages (the cut is picked
# per fold on the valid ones at home). One box a fold; the box stops itself 30 minutes after the last step.
#
#     nohup ~/kfold_v2.sh <k> > /data/out/kfold_v2_fold<k>.nohup 2>&1 < /dev/null &
set -u
k=$1
. ~/venv/bin/activate
cd ~
LOG=/data/out/kfold_v2.log
echo "start fold $k $(date -u +%FT%H:%M)" >> $LOG
python ~/train.py --arm fold$k --data /data/v2 --out /data/out_kfold_v2 --resolution 1120 --batch 2 --grad-accum 8 \
  --workers 2 --aug-backend kornia --weights rf-detr-medium.pth --epochs 15 --aug none --seed 1 \
  > /data/out/train_kfold_v2_fold$k.log 2>&1
echo "train-done fold $k $(date -u +%FT%H:%M)" >> $LOG
python ~/predict.py --checkpoint /data/out_kfold_v2/fold$k/checkpoint_best_total.pth --name rfdetr_kfold_v2_fold$k \
  --data /data/v2 --out /data/out --resolution 1120 --pids /data/v2/kfold_pids/fold${k}_predict.json \
  > /data/out/predict_kfold_v2_fold$k.log 2>&1
echo "predict-done fold $k $(date -u +%FT%H:%M)" >> $LOG
sleep 1800; sudo shutdown -h now
