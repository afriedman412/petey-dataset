#!/bin/bash
# Refit type / printed / split on the old and the new train-side key pages (same detector boxes, det_predictions),
# then the COCO-start detector's hybrid with each set of models on the same 315 test pages, then the scores.
set -u
P=/Users/user/Documents/code/petey
T=/Users/user/Documents/code/petey-dataset/runs/training
H=$T/typing_2026-11-12
B=/Users/user/Documents/code/petey-dataset/runs/benchmark
LOG=$H/run.log
cd $P || exit 1
mkdir -p $P/runs/benchmark
for v in old new; do
  mkdir -p $H/models_$v
  for t in type printed split; do
    if PYTHONPATH=.:eval venv/bin/python eval/${t}_train.py --key $H/key_$v --pred $B/det_predictions > $H/models_$v/${t}_train.log 2>&1 \
       && mv $P/runs/benchmark/${t}_model.json $H/models_$v/${t}_model.json; then :; else echo "$v $t FAILED" >> $LOG; fi
  done
  echo "$v models done $(date +%H:%M)" >> $LOG
done
for v in old new; do
  PYTHONPATH=.:eval venv/bin/python $T/hybrid.py rfdetr_coco_1120 --models $H/models_$v --pids $H/test_pids.json --suffix _typing_$v > $H/hybrid_$v.log 2>&1
  echo "$v hybrid done $(date +%H:%M)" >> $LOG
done
PYTHONPATH=.:eval /Users/user/Documents/code/petey-dataset/venv/bin/python /Users/user/Documents/code/petey-dataset/runs/signature_judge_2026-11-11/sig_step.py rfdetr_coco_1120_typing_new --pids $H/test_pids.json > $H/sig_step.log 2>&1
echo "sig step done $(date +%H:%M)" >> $LOG
PYTHONPATH=.:eval venv/bin/python $T/score_side.py rfdetr_coco_1120_typing_old rfdetr_coco_1120_typing_new rfdetr_coco_1120_typing_new_sig > $H/scores.txt 2>&1
echo "scoring-done $(date +%H:%M)" >> $LOG
