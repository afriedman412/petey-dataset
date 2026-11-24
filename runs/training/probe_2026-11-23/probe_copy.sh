#!/bin/bash
# Second use (2026-11-23, text ablation; the first, probe experiment, is probe_copy_v1.sh): fill petey-probe from
# petey-train, box to box, nothing from the laptop but the small scripts. Starts petey-probe if it is stopped (its
# public address changes on every start), opens SSH from that address to petey-train for the copy, has petey-train
# trust a throwaway key made on petey-probe, copies, then removes the key from both and the SSH rule (whatever
# happens). Copies from petey-train: the test side of build 89386fa0's key (page JSONs + one-page PDFs, ~200 MB),
# the petey_dataset package (the scorer) and commonforms_seen.json. Then starts ablate_box.sh on petey-probe, which
# stops that box when done.
#
#     bash runs/training/probe_2026-11-23/probe_copy.sh
set -eu
K=~/.ssh/benchmark-m4.pem; T=3.17.141.20; PROBE=i-095092abda5d979aa; SG=sg-027708213014579b7; R=us-east-2
HERE=$(cd "$(dirname "$0")" && pwd)
aws ec2 start-instances --region $R --instance-ids $PROBE > /dev/null
aws ec2 wait instance-running --region $R --instance-ids $PROBE
P=$(aws ec2 describe-instances --region $R --instance-ids $PROBE --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo "petey-probe at $P"
on_p() { ssh -n -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -i $K ubuntu@$P "$@"; }
in_p() { ssh -o BatchMode=yes -i $K ubuntu@$P "$@"; }                # reads stdin
on_t() { ssh -o BatchMode=yes -i $K ubuntu@$T "$@"; }
cleanup() {
  on_t "sed -i '/ probe-temp\$/d' ~/.ssh/authorized_keys" < /dev/null || true
  on_p 'rm -f ~/.ssh/probe_temp ~/.ssh/probe_temp.pub' || true
  aws ec2 revoke-security-group-ingress --region $R --group-id $SG \
    --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$P/32}]" > /dev/null || true
  echo "cleaned up: temp key removed, SSH rule revoked"
}
trap cleanup EXIT
aws ec2 authorize-security-group-ingress --region $R --group-id $SG \
  --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$P/32,Description=petey-probe-temp}]" > /dev/null
for i in $(seq 30); do on_p true 2>/dev/null && break; sleep 5; done   # sshd up after a start
on_p 'mkdir -p /data/abl/key /data/abl/repo && rm -f ~/.ssh/probe_temp*; ssh-keygen -q -t ed25519 -N "" -C probe-temp -f ~/.ssh/probe_temp'
on_p 'cat ~/.ssh/probe_temp.pub' | on_t 'cat >> ~/.ssh/authorized_keys'
S="ssh -o StrictHostKeyChecking=accept-new -i ~/.ssh/probe_temp"
on_p "rsync -a -e '$S' ubuntu@$T:/data/ds/runs/builds/89386fa0/key/test /data/abl/key/ && \
      rsync -a -e '$S' ubuntu@$T:/data/ds/petey_dataset /data/abl/repo/ && \
      rsync -a -e '$S' ubuntu@$T:/data/ds/runs/benchmark/commonforms_seen.json /data/abl/ && \
      echo pdfs \$(ls /data/abl/key/test/pages | wc -l) jsons \$(ls /data/abl/key/test/*.json | wc -l) && ls /data/probe/ours_s1.pth"
rsync -a -e "ssh -i $K" $HERE/text_ablate.py $HERE/ablate_predict.py $HERE/ablate_score.py $HERE/probe_regions.py \
  $HERE/ablate_box.sh ubuntu@$P:/data/abl/
on_p 'chmod +x /data/abl/ablate_box.sh; nohup /data/abl/ablate_box.sh > /data/abl/box.nohup 2>&1 < /dev/null & sleep 3; cat /data/abl/box.log'
