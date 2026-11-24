#!/bin/bash
# The day's three experiments again with the three-class detector (2026-11-23, Andrew: "set up all of the experiments
# we did today to run sequentially on that box with the three-class model"), on petey-probe, one after another; then
# stops the box 10 minutes later whatever happens. The checkpoint is /data/probe/3c.pth (remote_out/3c_e30).
#   1. probe: the model's features (probe_feats.py), refit with every model already in /data/probe/out (probe_fit.py)
#   2. text ablation: its boxes on the five text versions (ablate_predict.py), scored with typing (ablate_score.py)
#   3. position: its boxes on the swapped pages, scored with typing (swap_score.py)
# Scores twice: every test page, and only the pages whose forms it never trained on (clean_3c.json; it trained on
# split v2's train side). Log /data/abl/all_3c.log; reports in /data/probe/out and /data/abl/preds (tags _3c, _3c_clean).
set -u
LOG=/data/abl/all_3c.log; CK=/data/probe/3c.pth
trap 'echo "stopping $(date -u +%FT%H:%M)" >> $LOG; sleep 600; sudo shutdown -h now' EXIT
echo "start $(date -u +%FT%H:%M)" >> $LOG
cd /data/probe
~/venv/bin/python probe_feats.py --model 3c --ckpt $CK --regions regions.json --pages pages --out out > out/feats_3c.log 2>&1 \
  && ~/venv/bin/python probe_fit.py --regions regions.json --out out > out/fit_3c.log 2>&1 \
  && echo "probe done $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED probe" >> $LOG
cd /data/abl
~/venv/bin/python ablate_predict.py --model 3c --ckpt $CK --abl abl --version orig helv cour scramble blank --out preds \
  > predict_3c.log 2>&1 && ~/venv/bin/python ablate_predict.py --model 3c --ckpt $CK --abl swap --version tb lr same \
  --out preds >> predict_3c.log 2>&1 && echo "predict 3c done $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED predict 3c" >> $LOG
export PETEY_DATASET=/data/abl/repo PYTHONPATH=/data/abl/repo:/data/abl
for t in "" _clean; do
  pg=(); [ -n "$t" ] && pg=(--pages clean_3c.json)
  ~/venv/bin/python ablate_score.py --key key/test --preds preds --seen commonforms_seen.json "${pg[@]}" --tag _3c$t \
    > score_ablate_3c$t.log 2>&1 && echo "ablate score$t done $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED ablate score$t" >> $LOG
  c=$(~/venv/bin/python -c "import json; print(json.load(open('preds/ablate_results_3c$t.json'))['3c']['cut'])")
  ~/venv/bin/python swap_score.py --key key/test --swap swap --preds preds "${pg[@]}" --cut 3c=$c --tag _3c$t \
    > score_swap_3c$t.log 2>&1 && echo "swap score$t done $(date -u +%FT%H:%M)" >> $LOG || echo "FAILED swap score$t" >> $LOG
done
echo "all-3c-done $(date -u +%FT%H:%M)" >> $LOG
