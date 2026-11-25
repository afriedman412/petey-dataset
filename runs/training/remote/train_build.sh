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
# classes 4 (2026-11-24): plus the text group outline class, named <arm>4c.
#
# Settings by environment (2026-11-24, PLAN_NEXT_TRAIN_2026-11-23 "train_build.sh takes the damage setting, the
# number of passes and the cap"): AUG (none | speckle_noise | ...), EPOCHS (15), NQ (300: the box cap), SCORE (0;
# 1 = keep and stop by our val score, train.py --score-val, the prediction then from checkpoint_best_ours.pth),
# TAG (a suffix on the run's name), NOSTOP (1 = leave the box running), RESUME (a last.ckpt to carry on from).
#
#     AUG=speckle_noise EPOCHS=30 NQ=500 SCORE=1 nohup ~/train_build.sh 1 ours /data/ds/runs/builds/<commit> 4 > ... &
set -u
s=$1; arm=${2:-ours}; build=${3:-/data/build}; classes=${4:-1}
AUG=${AUG:-none}; EPOCHS=${EPOCHS:-15}; NQ=${NQ:-300}; SCORE=${SCORE:-0}; TAG=${TAG:-}; NOSTOP=${NOSTOP:-0}; WORKERS=${WORKERS:-2}; RESUME=${RESUME:-}
. ~/venv/bin/activate
cd ~
LOG=/data/out/train_build.log
mkdir -p /data/out
commit=$(basename $build); [ -f $build/COMMIT ] && commit=$(cat $build/COMMIT)
c3=; [ $classes = 3 ] && c3=3c; [ $classes = 4 ] && c3=4c
tag=${arm}${c3}_s$s; [ $arm = ours ] && [ -z "$c3" ] && tag=s$s   # the 11-23 manual-only run's names kept
tag=$tag$TAG
echo "start $arm$c3 seed $s $(date -u +%FT%H:%M) build $commit aug $AUG epochs $EPOCHS nq $NQ score $SCORE" >> $LOG
python - <<PY
import json
man = json.load(open("$build/key_pages/manifest.json"))
json.dump([m["pid"] for m in man if m["side"] in ("val", "test")], open("/data/out/build_valtest_pids.json", "w"))
json.dump([m["pid"] for m in man if m["side"] == "val"], open("/data/out/build_val_pids.json", "w"))
PY
predict_pids=/data/out/build_valtest_pids.json; val_pids=/data/out/build_val_pids.json
if [ -f $build/kfold_pids/$arm.json ]; then        # a fold (2026-11-24): its own valid pages pick and stop; its held-out + valid pages predicted
  python - <<PY
import json
f = json.load(open("$build/kfold_pids/$arm.json"))
json.dump(f["valid"], open("/data/out/${arm}_val_pids.json", "w"))
json.dump(sorted(set(f["valid"]) | set(f["test"])), open("/data/out/${arm}_predict_pids.json", "w"))
PY
  predict_pids=/data/out/${arm}_predict_pids.json; val_pids=/data/out/${arm}_val_pids.json
fi
score_args=
[ "$SCORE" = 1 ] && score_args="--score-val $build --val-pids $val_pids"
[ -n "$RESUME" ] && score_args="$score_args --resume $RESUME"      # RESUME=<last.ckpt>: carry a stopped run on to EPOCHS in total
python ~/train.py --arm $arm --data $build --out /data/out_build_$tag --resolution 1120 --batch 2 --grad-accum 8 \
  --workers $WORKERS --aug-backend kornia --weights rf-detr-medium.pth --epochs $EPOCHS --aug $AUG --seed $s --classes $classes \
  --num-queries $NQ $score_args > /data/out/train_build_$tag.log 2>&1
echo "train-done $arm$c3 seed $s $(date -u +%FT%H:%M)" >> $LOG
ck=/data/out_build_$tag/$arm/checkpoint_best_total.pth
[ "$SCORE" = 1 ] && [ -f /data/out_build_$tag/$arm/checkpoint_best_ours.pth ] && ck=/data/out_build_$tag/$arm/checkpoint_best_ours.pth
echo "predicting from $ck" >> $LOG
python ~/predict.py --checkpoint $ck --name rfdetr_build_$tag \
  --data $build --out /data/out --resolution 1120 --pids $predict_pids --classes $classes \
  --num-select $NQ > /data/out/predict_build_$tag.log 2>&1
echo "predict-done $arm$c3 seed $s $(date -u +%FT%H:%M)" >> $LOG
[ "$NOSTOP" = 1 ] && exit 0
sleep 1800; sudo shutdown -h now
