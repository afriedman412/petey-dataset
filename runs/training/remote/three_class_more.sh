#!/bin/bash
# After three_class_run.sh (15 epochs + predictions; Andrew, 2026-11-13: "maybe we should adjust the run to go beyond
# 15 passes if the score keeps going up"): if the valid F1's best epoch is among the last three (still rising), stop
# three_class_run.sh before its shutdown, carry the run on to 30 epochs from last.ckpt (early stopping still on),
# predict again as rfdetr_3c_both_e30 / rfdetr_3c_both_e30_cf, then stop the box 15 minutes later. Otherwise do nothing
# (three_class_run.sh stops the box as planned).
D=/data/out_3c/both
LOG=/data/out/three_class_more.log
while ! grep -q "^done" /data/out/three_class.log 2>/dev/null; do sleep 30; done
read L B < <(python3 -c "
import csv; r=[x for x in csv.DictReader(open('$D/metrics.csv')) if x.get('val/F1')]
s=[(float(x['val/F1']), int(x['epoch'])) for x in r]; print(s[-1][1], max(s)[1])")
echo "last epoch $L best epoch $B $(date)" >> $LOG
if [ "$L" -ge 14 ] && [ "$B" -ge $((L-2)) ]; then
  kill $(pgrep -f "^/bin/bash /home/ubuntu/three_class_run.sh") 2>/dev/null     # its sleep + shutdown never run
  cp $D/checkpoint_best_total.pth $D/checkpoint_best_total_e15.pth; cp $D/metrics.csv $D/metrics_e15.csv
  echo "continuing to 30 epochs $(date)" >> $LOG
  . /home/ubuntu/venv/bin/activate; cd /home/ubuntu
  python /home/ubuntu/train.py --arm both --data /data/v2_3c --out /data/out_3c --wandb --resolution 1120 --batch 2 \
    --grad-accum 8 --workers 2 --aug-backend kornia --weights rf-detr-medium.pth --epochs 30 --classes 3 \
    --resume $D/last.ckpt > /data/out/train_3c_e30.log 2>&1
  echo "train-e30-done $(date)" >> $LOG
  python /home/ubuntu/predict.py --checkpoint $D/checkpoint_best_total.pth --name rfdetr_3c_both_e30 --data /data/v2_3c \
    --out /data/out --resolution 1120 --classes 3 > /data/out/predict_3c_e30.log 2>&1
  python /home/ubuntu/predict.py --checkpoint $D/checkpoint_best_total.pth --name rfdetr_3c_both_e30_cf --data /data/cf \
    --out /data/out --resolution 1120 --classes 3 > /data/out/predict_3c_e30_cf.log 2>&1
  echo "more-done $(date)" >> $LOG
  sleep 900; sudo shutdown -h now
else
  echo "plateaued: no continuation $(date)" >> $LOG
fi
