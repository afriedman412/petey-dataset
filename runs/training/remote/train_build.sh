#!/bin/bash
# A detector trained on a dataset build (Andrew, 2026-11-22: "save the unsaved changes, build the key, build the data
# set, and kick off the training run"; 2026-11-23: the bulk + manual run on the build's `both` arm). Data: a build
# (runs/builds/<commit>/, scripts/build_dataset.py): coco/<arm> (ours: the train side; both: the train side and the
# bulk pages; valid = the val side), key_pages (every key page, manifest.json). Recipe = the 2026-11-22 k-fold's (the
# 2026-11-21 "none" pilot: COCO start, 1120 px, 15 passes, no damage), one seed a box; the box predicts the val and
# test pages (cut picked on val at home) and stops itself 30 minutes later.
#
#     nohup ~/train_build.sh <seed> [arm=ours] [build=/data/build] [classes=1] > /data/out/train_build_<arm>_s<seed>.nohup 2>&1 < /dev/null &
#
# classes 3: the three-class detector (text / choice / printed; the build made with --classes 3), named <arm>3c.
set -u
s=$1; arm=${2:-ours}; build=${3:-/data/build}; classes=${4:-1}
. ~/venv/bin/activate
cd ~
LOG=/data/out/train_build.log
mkdir -p /data/out
commit=$(basename $build); [ -f $build/COMMIT ] && commit=$(cat $build/COMMIT)
c3=; [ $classes = 3 ] && c3=3c
tag=${arm}${c3}_s$s; [ $arm = ours ] && [ -z "$c3" ] && tag=s$s   # the 11-23 manual-only run's names kept
echo "start $arm$c3 seed $s $(date -u +%FT%H:%M) build $commit" >> $LOG
python ~/train.py --arm $arm --data $build --out /data/out_build_$tag --resolution 1120 --batch 2 --grad-accum 8 \
  --workers 2 --aug-backend kornia --weights rf-detr-medium.pth --epochs 15 --aug none --seed $s --classes $classes \
  > /data/out/train_build_$tag.log 2>&1
echo "train-done $arm$c3 seed $s $(date -u +%FT%H:%M)" >> $LOG
python - <<PY
import json
man = json.load(open("$build/key_pages/manifest.json"))
json.dump([m["pid"] for m in man if m["side"] in ("val", "test")], open("/data/out/build_valtest_pids.json", "w"))
PY
python ~/predict.py --checkpoint /data/out_build_$tag/$arm/checkpoint_best_total.pth --name rfdetr_build_$tag \
  --data $build --out /data/out --resolution 1120 --pids /data/out/build_valtest_pids.json --classes $classes \
  > /data/out/predict_build_$tag.log 2>&1
echo "predict-done $arm$c3 seed $s $(date -u +%FT%H:%M)" >> $LOG
sleep 1800; sudo shutdown -h now
