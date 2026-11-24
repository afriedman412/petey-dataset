#!/bin/bash
# The bulk + manual run, built and trained on the box (Andrew, 2026-11-23: build the bulk half "remotely", the PDFs
# "from the S3 bucket directly"). The box reads the bucket through its instance role (petey-train-pdfs-read, read-only
# on petey-source-pdfs-2026). In order: the blanks and the scraped PDFs synced from the bucket into the repo checkout
# (/data/ds, at the commit), the dataset built with its bulk half (scripts/build_dataset.py --bulk: every PDF checked
# against its checksum), then train_build.sh on the `both` arm, which predicts and stops the box. A failed step stops
# the box too (30 minutes later), and the log says which.
#
#     nohup ~/bulk_chain.sh <commit> [classes=1] > /data/out/bulk_chain.nohup 2>&1 < /dev/null &
#
# classes 3: the build's COCO files and the run three-class (text / choice / printed), on a box of its own (a build
# folder is named by its commit alone, and a build removes the ones before it).
set -u
c=$1; classes=${2:-1}
LOG=/data/out/bulk_chain.log
mkdir -p /data/out
fail() { echo "FAILED: $1 $(date -u +%FT%H:%M)" >> $LOG; sleep 1800; sudo shutdown -h now; exit 1; }
cd /data/ds
[ "$(git rev-parse --short=8 HEAD)" = "$c" ] || fail "checkout is not $c"
aws configure set default.s3.max_concurrent_requests 64
echo "sync start $(date -u +%FT%H:%M)" >> $LOG
aws s3 sync s3://petey-source-pdfs-2026/source_pdfs source_pdfs --only-show-errors --exclude "*/_manifest.json" || fail "sync source_pdfs"
for a in wild_gov wild_private; do
  aws s3 sync s3://petey-source-pdfs-2026/bulk_pdfs/$a runs/acquisition/$a/pdf --only-show-errors || fail "sync $a"
done
echo "sync done $(date -u +%FT%H:%M) $(du -sh source_pdfs runs/acquisition | tr '\n' ' ')" >> $LOG
PYTHONPATH=. ~/venv_build/bin/python -u scripts/build_dataset.py --bulk --classes $classes --workers 4 > /data/out/build_$c.log 2>&1 || fail "build (see /data/out/build_$c.log)"
echo "build done $(date -u +%FT%H:%M)" >> $LOG
echo $c > runs/builds/$c/COMMIT
~/train_build.sh 1 both /data/ds/runs/builds/$c $classes > /data/out/train_build_both_c${classes}_s1.nohup 2>&1
