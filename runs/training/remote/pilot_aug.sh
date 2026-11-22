#!/bin/bash
# Augmentation pilots (Andrew, 2026-11-21: "how do we decide how much is the correct amount" -> pilots on val): the
# ours arm (validated train side, 4,036 pages / 151,727 fields) from COCO at 1120 px, coco_1120's settings, one run a
# setting: none twice (seeds 1, 2: the rerun noise), light, medium. Predictions on v2/key_pages (val + test; only val
# is looked at). The box stops itself 30 min after the last step.
. ~/venv/bin/activate
cd ~
LOG=/data/out/pilot_aug.log
for spec in "none_s1 none 1" "none_s2 none 2" "light_s1 light 1" "medium_s1 medium 1"; do
  set -- $spec; name=$1; aug=$2; seed=$3
  echo "start $name $(date)" >> $LOG
  python ~/train.py --arm ours --data /data/v2 --out /data/out_aug/$name --resolution 1120 --batch 2 --grad-accum 8 \
    --workers 2 --aug-backend kornia --weights rf-detr-medium.pth --epochs 15 --aug $aug --seed $seed \
    > /data/out/train_pilot_$name.log 2>&1
  echo "train-done $name $(date)" >> $LOG
  python ~/predict.py --checkpoint /data/out_aug/$name/ours/checkpoint_best_total.pth --name rfdetr_pilot_$name \
    --data /data/v2 --out /data/out --resolution 1120 > /data/out/predict_pilot_$name.log 2>&1
  echo "predict-done $name $(date)" >> $LOG
done
echo "pilot-done $(date)" >> $LOG
sleep 1800; sudo shutdown -h now
