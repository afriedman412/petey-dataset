#!/bin/bash
# Position test on petey-probe (2026-11-23): halves swapped on every untouched test page (swap_pages.py), three
# detectors over tb / lr / same (ablate_predict.py), scored against the untouched key (swap_score.py); then stops the
# box 10 minutes later whatever happens. Uses what the text ablation left in /data/abl (abl/orig, key/test,
# preds/<model>/orig, repo). Results /data/abl/preds/swap_report.md + swap_results.json; log /data/abl/swap.log.
set -u
A=/data/abl; LOG=$A/swap.log
cd $A
trap 'echo "stopping $(date -u +%FT%H:%M)" >> $LOG; sleep 600; sudo shutdown -h now' EXIT
echo "start $(date -u +%FT%H:%M)" >> $LOG
~/venv/bin/python swap_pages.py --abl abl --key key/test --out swap >> $LOG 2>&1 || { echo "FAILED swap" >> $LOG; exit 1; }
for m in ours_s1 ffdetr ffdnet; do
  ck=(); [ $m = ours_s1 ] && ck=(--ckpt /data/probe/ours_s1.pth)
  ~/venv/bin/python ablate_predict.py --model $m "${ck[@]}" --abl swap --version tb lr same --out preds \
    > swap_predict_$m.log 2>&1 && echo "predict $m $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED predict $m" >> $LOG
done
PETEY_DATASET=$A/repo PYTHONPATH=$A/repo:$A ~/venv/bin/python swap_score.py --key key/test --swap swap --preds preds \
  > swap_score.log 2>&1 && echo "swap-done $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED score" >> $LOG
