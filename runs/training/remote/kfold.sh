#!/bin/bash
# The detector's five-fold run (Andrew, 2026-11-10): each fold trained at 1120 px like the best arm, then predicted on
# its held-out forms' key pages only. Outputs /data/out_kfold/fold<k>/ and /data/out/predictions/rfdetr_fold<k>_all/.
. ~/venv/bin/activate
cd ~
for k in 0 1 2 3 4; do
  python train.py --arm fold$k --data /data/v1 --out /data/out_kfold --wandb --resolution 1120 --batch 4 --grad-accum 4 > /data/out/train_fold$k.log 2>&1
  python - <<PY
import json; json.dump(json.load(open("/data/v1/folds.json"))["$k"]["test_pids"], open("/data/out_kfold/fold${k}_pids.json", "w"))
PY
  python predict.py --checkpoint /data/out_kfold/fold$k/checkpoint_best_total.pth --name rfdetr_fold$k --data /data/v1 --out /data/out --resolution 1120 --pids /data/out_kfold/fold${k}_pids.json > /data/out/predict_fold$k.log 2>&1
  echo "fold $k done $(date -u +%H:%M)" >> /data/out/kfold.log
done
echo kfold-done >> /data/out/kfold.log
