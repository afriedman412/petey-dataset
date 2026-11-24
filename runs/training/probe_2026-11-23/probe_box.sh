#!/bin/bash
# Probe experiment on its own box (petey-probe, 2026-11-23): set up, pool features for every model available now
# (all but both_s1, which petey-train adds after its training run; probe_chain.sh there repeats the full set), fit,
# report, then stop the box 10 minutes later whatever happens. Inputs in /data/probe: pages/ (val + test key pages
# + manifest.json), ours_s1.pth, regions.json, the scripts. Results /data/probe/out/report.md; log /data/probe/out/box.log.
set -u
P=/data/probe; OUT=$P/out; LOG=$OUT/box.log
mkdir -p $OUT; cd $P
trap 'echo "stopping $(date -u +%FT%H:%M)" >> $LOG; sleep 600; sudo shutdown -h now' EXIT
echo "setup $(date -u +%FT%H:%M)" >> $LOG
# torch pinned to petey-train's: unpinned, pip pulls a CUDA 13.2 build this AMI's driver can't load (2026-11-23)
[ -x ~/venv/bin/python ] || { /opt/pytorch/bin/python -m venv ~/venv && ~/venv/bin/pip install -q torch==2.7.0 \
  torchvision==0.22.0 "rfdetr==1.12.0" huggingface_hub pillow scikit-learn > $OUT/setup.log 2>&1; } \
  || { echo "FAILED setup" >> $LOG; exit 1; }
echo "setup done $(date -u +%FT%H:%M)" >> $LOG
for m in pixels random dinov2 coco ffdetr ours_s1; do
  ck=(); [ $m = ours_s1 ] && ck=(--ckpt $P/ours_s1.pth)                    # --ckpt replaces the named model's weights
  ~/venv/bin/python probe_feats.py --model $m --regions regions.json --pages pages --out $OUT "${ck[@]}" \
    > $OUT/feats_$m.log 2>&1 && echo "feats $m $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED feats $m" >> $LOG
done
~/venv/bin/python probe_fit.py --regions regions.json --out $OUT > $OUT/fit.log 2>&1 \
  && echo "probe-done $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED fit" >> $LOG
