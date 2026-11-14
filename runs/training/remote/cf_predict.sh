#!/bin/bash
# Plan C1 (petey docs/PLAN_LOCAL_STAGES_2026-11-13.md): the v2 detector and the previous COCO-start detector on the
# CommonForms test pages (/data/cf/key_pages, from runs/training/cf_eval/render.py), every box down to a low score;
# then the box stops itself 15 minutes later.
. ~/venv/bin/activate
cd ~
python ~/predict.py --checkpoint /data/out_v2/both/checkpoint_best_total.pth --name rfdetr_v2_both_cf --data /data/cf \
  --out /data/out --resolution 1120 > /data/out/predict_v2_cf.log 2>&1
python ~/predict.py --checkpoint /data/out_coco1120/ours/checkpoint_best_total.pth --name rfdetr_coco_1120_cf \
  --data /data/cf --out /data/out --resolution 1120 > /data/out/predict_coco_cf.log 2>&1
echo "cf-done $(date)" >> /data/out/cf_predict.log
sleep 900; sudo shutdown -h now
