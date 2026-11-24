#!/bin/bash
# Probe experiment on the box (2026-11-23, Andrew: "run it remotely so I don't have to keep the laptop open"). Waits
# for the bulk + manual run (bulk_chain.sh -> train_build.sh 1 both) to predict, cancels train_build.sh's own
# shutdown, pools every model's features over regions.json (probe_feats.py), fits and reports (probe_fit.py), then
# stops the box 10 minutes later. Stops the box whatever happens, and gives up waiting after 30 hours.
# Results: /data/out/probe/report.md, results.json; log /data/out/probe/chain.log.
#
#     nohup ~/probe/probe_chain.sh > /data/out/probe_chain.nohup 2>&1 < /dev/null &
set -u
OUT=/data/out/probe; LOG=$OUT/chain.log
mkdir -p $OUT
cd ~/probe
trap 'echo "stopping $(date -u +%FT%H:%M)" >> $LOG; sleep 600; sudo shutdown -h now' EXIT
echo "waiting $(date -u +%FT%H:%M)" >> $LOG
for i in $(seq 900); do
  grep -q 'predict-done both seed 1' /data/out/train_build.log && break
  sleep 120
done
grep -q 'predict-done both seed 1' /data/out/train_build.log || { echo "gave up waiting" >> $LOG; exit 1; }
pkill -f train_build.sh; pkill -f "sleep 1800"
echo "training done, probe start $(date -u +%FT%H:%M)" >> $LOG
for m in pixels random dinov2 coco ffdetr ours_s1 both_s1; do
  ~/venv/bin/python probe_feats.py --model $m --regions regions.json --pages /data/build/key_pages --out $OUT \
    > $OUT/feats_$m.log 2>&1 && echo "feats $m $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED feats $m" >> $LOG
done
~/venv_probe/bin/python probe_fit.py --regions regions.json --out $OUT > $OUT/fit.log 2>&1 \
  && echo "probe-done $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED fit" >> $LOG
