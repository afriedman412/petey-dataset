#!/bin/bash
# Text ablation on petey-probe (2026-11-23): the five text versions of every test page (text_ablate.py), three
# detectors over each (ablate_predict.py: ours_s1, ffdetr, ffdnet), scored (ablate_score.py); then stops the box 10
# minutes later whatever happens. Inputs in /data/abl (probe_copy.sh fills it from petey-train): key/test (page JSONs +
# pages/*.pdf, build 89386fa0), repo/petey_dataset, commonforms_seen.json, the scripts; ours_s1.pth in /data/probe.
# Results /data/abl/preds/ablate_report.md + ablate_results.json; log /data/abl/box.log.
set -u
A=/data/abl; LOG=$A/box.log
cd $A
trap 'echo "stopping $(date -u +%FT%H:%M)" >> $LOG; sleep 600; sudo shutdown -h now' EXIT
echo "setup $(date -u +%FT%H:%M)" >> $LOG
# torch pinned: unpinned, pip pulls a CUDA 13.2 build this AMI's driver can't load
~/venv/bin/pip install -q torch==2.7.0 torchvision==0.22.0 pymupdf==1.28.2 ultralytics==8.4.208 > $A/setup.log 2>&1 \
  || { echo "FAILED setup" >> $LOG; exit 1; }
echo "setup done $(date -u +%FT%H:%M)" >> $LOG
for v in orig helv cour scramble blank; do                # one process a version (4 vCPUs)
  ~/venv/bin/python text_ablate.py --pages key/test/pages --out abl --versions $v > ablate_$v.log 2>&1 &
done
wait
grep -h '"pages"' ablate_*.log >> $LOG
echo "pages done $(date -u +%FT%H:%M)" >> $LOG
V="orig helv cour scramble blank"
~/venv/bin/python ablate_predict.py --model ours_s1 --ckpt /data/probe/ours_s1.pth --abl abl --version $V --out preds \
  > predict_ours_s1.log 2>&1 && echo "predict ours_s1 $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED predict ours_s1" >> $LOG
~/venv/bin/python ablate_predict.py --model ffdetr --abl abl --version $V --out preds \
  > predict_ffdetr.log 2>&1 && echo "predict ffdetr $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED predict ffdetr" >> $LOG
~/venv/bin/python ablate_predict.py --model ffdnet --abl abl --version $V --out preds \
  > predict_ffdnet.log 2>&1 && echo "predict ffdnet $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED predict ffdnet" >> $LOG
PETEY_DATASET=$A/repo PYTHONPATH=$A/repo:$A ~/venv/bin/python ablate_score.py --key key/test --preds preds \
  --seen commonforms_seen.json > score.log 2>&1 && echo "ablate-done $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED score" >> $LOG
