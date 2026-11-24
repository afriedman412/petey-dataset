#!/bin/bash
# Resolution test, manual only (Andrew, 2026-11-23: "a manual-only experiment to evaluate training at an even higher
# resolution than we are currently using"). Same build (f3b20fb1), arm (ours), recipe (train_build.sh's: COCO start,
# 15 passes, no damage, batch 2 x 8) and seeds as the 11-23 manual-only runs at 1120 px; only the resolution changes.
# Runs one after another, seed 1 at both resolutions first; each predicts the val and test pages at its own resolution.
# The box stops itself 30 minutes after the last one. The pages are 144 dpi (1224 x 1584 for letter): 1568 is about
# their full height, so going past it needs a build rendered at a higher dpi.
#
#     nohup ~/res_chain.sh /data/f3b20fb1 "1344 1" "1568 1" "1344 2" "1568 2" > /data/out/res_chain.nohup 2>&1 < /dev/null &
set -u
build=$1; shift
. ~/venv/bin/activate
cd ~
LOG=/data/out/res_chain.log
mkdir -p /data/out
python - <<PY
import json
man = json.load(open("$build/key_pages/manifest.json"))
json.dump([m["pid"] for m in man if m["side"] in ("val", "test")], open("/data/out/build_valtest_pids.json", "w"))
PY
for spec in "$@"; do
  set -- $spec; r=$1; s=$2; tag=r${r}_s$s
  echo "start $tag $(date -u +%FT%H:%M)" >> $LOG
  python ~/train.py --arm ours --data $build --out /data/out_$tag --resolution $r --batch 2 --grad-accum 8 \
    --workers 2 --aug-backend kornia --weights rf-detr-medium.pth --epochs 15 --aug none --seed $s \
    > /data/out/train_$tag.log 2>&1 || { echo "FAILED train $tag $(date -u +%FT%H:%M)" >> $LOG; continue; }
  echo "train-done $tag $(date -u +%FT%H:%M)" >> $LOG
  python ~/predict.py --checkpoint /data/out_$tag/ours/checkpoint_best_total.pth --name rfdetr_build_$tag \
    --data $build --out /data/out --resolution $r --pids /data/out/build_valtest_pids.json \
    > /data/out/predict_$tag.log 2>&1 || { echo "FAILED predict $tag $(date -u +%FT%H:%M)" >> $LOG; continue; }
  echo "predict-done $tag $(date -u +%FT%H:%M)" >> $LOG
done
echo "all-done $(date -u +%FT%H:%M)" >> $LOG
sleep 1800; sudo shutdown -h now
