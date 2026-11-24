#!/bin/bash
# Painting on / off on petey-probe (paint_render.py says what the arms are). The 11-23 build recipe (COCO start,
# 1120 px, batch 2 x 8, no damage) but 6 passes, seed 1, one arm after the other; each arm predicts the val and
# test pages (cut picked on val at home). The box stops itself 30 minutes after the end, or after a failed step.
#
#     nohup /data/pt/paint_box.sh > /data/pt/box.nohup 2>&1 < /dev/null &
set -u
B=/data/pt/build; LOG=/data/pt/box.log; S=${SEED:-1}; E=${EPOCHS:-6}
stop() { echo "$1 $(date -u +%FT%H:%M)" >> $LOG; sleep 1800; sudo shutdown -h now; exit 0; }
echo "start $(date -u +%FT%H:%M)" >> $LOG
cd /data/pt
if [ ! -f $B/paint_test.json ]; then                                # a restart keeps the render
  PYTHONPATH=/data/ds PETEY_DATASET=/data/ds ~/venv_build/bin/python -u paint_render.py $B > /data/pt/render.log 2>&1 \
    || stop "FAILED: render (see render.log)"
  echo "render-done $(date -u +%FT%H:%M)" >> $LOG
fi
python3 - <<PY
import json
man = json.load(open("$B/key_pages/manifest.json"))
json.dump([m["pid"] for m in man if m["side"] in ("val", "test")], open("/data/pt/valtest_pids.json", "w"))
PY
. ~/venv/bin/activate
cd ~
for arm in paint_on paint_off; do
  python ~/train.py --arm $arm --data $B --out /data/pt/out_s$S --resolution 1120 --batch 2 --grad-accum 8 --workers 2 \
    --aug-backend kornia --weights rf-detr-medium.pth --epochs $E --aug none --seed $S > /data/pt/train_${arm}_s$S.log 2>&1 \
    || stop "FAILED: train $arm"
  echo "train-done $arm $(date -u +%FT%H:%M)" >> $LOG
  python ~/predict.py --checkpoint /data/pt/out_s$S/$arm/checkpoint_best_total.pth --name rfdetr_${arm}_s$S --data $B \
    --out /data/pt/out --resolution 1120 --pids /data/pt/valtest_pids.json > /data/pt/predict_${arm}_s$S.log 2>&1 \
    || stop "FAILED: predict $arm"
  echo "predict-done $arm $(date -u +%FT%H:%M)" >> $LOG
done
stop "all-done"
