#!/bin/bash
# Training set v2 (Andrew, 2026-11-12: "go for it with the full (bulk + validated) data set ... train COCO"): the both
# arm = his validated forms (cleaned labels, the validated bulk forms) + the scraped pages (publisher labels, FFDNet
# ignore areas painted on v1's images), from COCO RF-DETR medium at 1120 px with coco_1120's settings (L4: batch 2 x
# accum 8). Then predictions on v2/key_pages (the rebuilt key's val + test pages) for the new model AND the previous
# COCO-start model, so both are scored on the same pages. The box stops itself 45 min after the script ends.
. ~/venv/bin/activate
cd ~
python ~/train.py --arm both --data /data/v2 --out /data/out_v2 --wandb --resolution 1120 --batch 2 --grad-accum 8 \
  --workers 2 --aug-backend kornia --weights rf-detr-medium.pth --epochs 15 > /data/out/train_v2_both.log 2>&1
echo "train-done $(date)" >> /data/out/v2_both.log
python ~/predict.py --checkpoint /data/out_v2/both/checkpoint_best_total.pth --name rfdetr_v2_both --data /data/v2 \
  --out /data/out --resolution 1120 > /data/out/predict_v2_both.log 2>&1
python ~/predict.py --checkpoint /data/out_coco1120/ours/checkpoint_best_total.pth --name rfdetr_coco_1120_v2pages \
  --data /data/v2 --out /data/out --resolution 1120 > /data/out/predict_coco_v2pages.log 2>&1
echo "v2-done $(date)" >> /data/out/v2_both.log
sleep 2700; sudo shutdown -h now
