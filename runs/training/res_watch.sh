#!/bin/bash
# Pulls each run of the resolution test (remote/res_chain.sh) home as it finishes: the val + test predictions into
# runs/benchmark/predictions/rfdetr_build_r<res>_s<seed>_all, the checkpoint, metrics and logs into
# runs/training/remote_out/res_f3b20fb1/r<res>_s<seed>. After each pull, scores every run home so far beside the
# 1120 px seeds (build_eval.py -> res_results.txt). The box stops itself; this script stops and terminates nothing.
#
#     runs/training/res_watch.sh <ip> "1344 1" "1568 1" "1344 2" "1568 2"
set -u
DS=/Users/user/Documents/code/petey-dataset; T=$DS/runs/training; K=~/.ssh/benchmark-m4.pem
LOG=$T/res_watch.log; ip=$1; shift
names="rfdetr_build_s1 rfdetr_build_s2"
for spec in "$@"; do
  set -- $spec; tag=r$1_s$2
  until ssh -n -o ConnectTimeout=10 -o BatchMode=yes -i $K ubuntu@$ip "grep -q -E '(predict-done|FAILED [a-z]+) $tag' /data/out/res_chain.log" 2>/dev/null; do sleep 300; done
  if ssh -n -o BatchMode=yes -i $K ubuntu@$ip "grep -q 'FAILED [a-z]* $tag' /data/out/res_chain.log"; then
    echo "FAILED $tag $(date)" >> $LOG; continue
  fi
  mkdir -p $T/remote_out/res_f3b20fb1/$tag $DS/runs/benchmark/predictions/rfdetr_build_${tag}_all
  rsync -a -e "ssh -i $K" ubuntu@$ip:/data/out_$tag/ours/checkpoint_best_total.pth ubuntu@$ip:/data/out_$tag/ours/run.json \
    ubuntu@$ip:/data/out_$tag/ours/metrics.csv ubuntu@$ip:/data/out/train_$tag.log ubuntu@$ip:/data/out/predict_$tag.log \
    $T/remote_out/res_f3b20fb1/$tag/
  rsync -a -e "ssh -i $K" ubuntu@$ip:/data/out/predictions/rfdetr_build_${tag}_all/ $DS/runs/benchmark/predictions/rfdetr_build_${tag}_all/
  echo "pulled $tag $(date)" >> $LOG
  names="$names rfdetr_build_$tag"
  (cd $DS && venv/bin/python runs/training/build_eval.py --names $names > $T/res_results.txt 2>&1)
done
echo "all-done $(date)" >> $LOG
