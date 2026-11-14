#!/bin/bash
# The three-class detector, start to finish, unattended (Andrew, 2026-11-13: "prep everything now so we just activate it
# when ready"). Runs at every boot (crontab @reboot) but only does anything when /data/three_class/READY exists; it
# removes the flag first, so a later reboot does not rerun it. Activation = set the flag, then start the instance.
#   1. Jev on the scraped boxes the signature judge was unsure of (three_class/jev_box.py; ~26k boxes, ~1 h, ~$1.5)
#   2. labels v2_3c (merge_3c.py): text / choice / printed, the scraped signatures from step 1
#   3. COCO with three categories (coco.py, CLASSES=3)
#   4. train the both arm from COCO weights at 1120 px, 15 epochs (~17 h on the L4)
#   5. predict the v2 key pages (val + test) and the CommonForms test pages with the three-class model
#   6. stop the box 15 minutes later (also straight after a failed step 1)
set -u
[ -f /data/three_class/READY ] || exit 0
rm -f /data/three_class/READY
LOG=/data/out/three_class.log
echo "start $(date)" >> $LOG
cd /home/ubuntu/code/petey && PYTHONPATH=.:eval /home/ubuntu/venv_score/bin/python /data/three_class/jev_box.py \
  --images /data/v1/images/wild --labels /data/v2/labels/wild.jsonl --model /data/three_class/judge_model.json \
  > /data/out/three_class_jev.log 2>&1 || { echo "jev FAILED $(date)" >> $LOG; sudo shutdown -h now; exit 1; }
echo "jev-done $(date)" >> $LOG
python3 /data/three_class/merge_3c.py --signatures /data/three_class/signatures.json --root /data >> $LOG 2>&1
cd /data && CLASSES=3 TRAINING_SET=v2_3c python3 /data/coco.py >> $LOG 2>&1
echo "coco-done $(date)" >> $LOG
. /home/ubuntu/venv/bin/activate
cd /home/ubuntu
python /home/ubuntu/train.py --arm both --data /data/v2_3c --out /data/out_3c --wandb --resolution 1120 --batch 2 \
  --grad-accum 8 --workers 2 --aug-backend kornia --weights rf-detr-medium.pth --epochs 15 --classes 3 \
  > /data/out/train_3c.log 2>&1
echo "train-done $(date)" >> $LOG
python /home/ubuntu/predict.py --checkpoint /data/out_3c/both/checkpoint_best_total.pth --name rfdetr_3c_both \
  --data /data/v2_3c --out /data/out --resolution 1120 --classes 3 > /data/out/predict_3c.log 2>&1
python /home/ubuntu/predict.py --checkpoint /data/out_3c/both/checkpoint_best_total.pth --name rfdetr_3c_both_cf \
  --data /data/cf --out /data/out --resolution 1120 --classes 3 > /data/out/predict_3c_cf.log 2>&1
echo "done $(date)" >> $LOG
sleep 900; sudo shutdown -h now
