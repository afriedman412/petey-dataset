#!/bin/bash
# On the box (2026-11-21, Andrew away with the laptop): once the four pilots are done, cancel pilot_aug.sh's own
# shutdown, run the val damage test for all four here (same device for every pilot), then stop the box 10 min later.
# Results: /data/out/aug_val/<pilot>/<damage>/; log /data/out/pilot_val.log; "val-all-done" in pilot_aug.log.
LOG=/data/out/pilot_aug.log
until grep -q pilot-done $LOG; do sleep 60; done
pkill -f pilot_aug.sh; pkill -f "sleep 1800"
. ~/venv/bin/activate
for name in none_s1 none_s2 light_s1 medium_s1; do
  python /data/aug_val/predict_val_box.py --pilot $name >> /data/out/pilot_val.log 2>&1
  echo "val-done $name $(date)" >> $LOG
done
echo "val-all-done $(date)" >> $LOG
sleep 600; sudo shutdown -h now
