#!/bin/bash
# Fill petey-probe from petey-train for the painting test, box to box (probe_copy.sh's pattern: the SSH rule from
# petey-probe's address and a throwaway key, both removed whatever happens). Copies: the clean checkout at 89386fa0
# (/data/ds, its bulk PDFs included, no blanks, no builds) and build 89386fa0 (/data/pt/build, without the k-fold
# folders); then checks the copy against petey-train by checksum. From the Mac only the small scripts.
#
#     bash runs/training/paint_test_2026-11-23/paint_copy.sh <petey-probe public ip>
set -eu
K=~/.ssh/benchmark-m4.pem; T=3.17.141.20; P=$1; SG=sg-027708213014579b7; R=us-east-2
HERE=$(cd "$(dirname "$0")" && pwd); REMOTE=$HERE/../remote
on_p() { ssh -n -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -i $K ubuntu@$P "$@"; }
on_t() { ssh -o BatchMode=yes -i $K ubuntu@$T "$@"; }
cleanup() {
  on_t "sed -i '/ paint-temp\$/d' ~/.ssh/authorized_keys" < /dev/null || true
  on_p 'rm -f ~/.ssh/paint_temp ~/.ssh/paint_temp.pub' || true
  aws ec2 revoke-security-group-ingress --region $R --group-id $SG \
    --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$P/32}]" > /dev/null || true
  echo "cleaned up: temp key removed, SSH rule revoked"
}
trap cleanup EXIT
aws ec2 authorize-security-group-ingress --region $R --group-id $SG \
  --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$P/32,Description=petey-probe-temp}]" > /dev/null
on_p 'sudo mkdir -p /data/ds /data/pt && sudo chown ubuntu /data/ds /data/pt; rm -f ~/.ssh/paint_temp*; ssh-keygen -q -t ed25519 -N "" -C paint-temp -f ~/.ssh/paint_temp'
on_p 'cat ~/.ssh/paint_temp.pub' | on_t 'cat >> ~/.ssh/authorized_keys'
S="ssh -o StrictHostKeyChecking=accept-new -i ~/.ssh/paint_temp"
on_p "rsync -a -e '$S' --exclude /runs/builds --exclude /source_pdfs ubuntu@$T:/data/ds/ /data/ds/ && echo checkout copied"
on_p "rsync -a -e '$S' --exclude /coco/fold\* --exclude /kfold_pids ubuntu@$T:/data/ds/runs/builds/89386fa0/ /data/pt/build/ && echo build copied"
SUMS='cd /data/ds && git rev-parse HEAD && git status --porcelain | wc -l && cd $0 && sha256sum manifest.json key_pages/manifest.json labels/ours.jsonl labels/bulk.jsonl coco/ours/train/_annotations.coco.json coco/both/train/_annotations.coco.json && ls images | wc -l && find runs/acquisition /data/ds/runs/acquisition -maxdepth 0 2>/dev/null; du -sh /data/ds/runs/acquisition'
a=$(on_t "bash -c '$SUMS' /data/ds/runs/builds/89386fa0" < /dev/null); b=$(on_p "bash -c '$SUMS' /data/pt/build")
echo "$b"
[ "$a" = "$b" ] && echo "COPY MATCHES petey-train" || { echo "COPY DIFFERS:"; diff <(echo "$a") <(echo "$b"); exit 1; }
rsync -a -e "ssh -i $K" $HERE/paint_render.py $HERE/paint_box.sh ubuntu@$P:/data/pt/
rsync -a -e "ssh -i $K" $REMOTE/train.py $REMOTE/predict.py ubuntu@$P:~/
on_p 'chmod +x /data/pt/paint_box.sh'
