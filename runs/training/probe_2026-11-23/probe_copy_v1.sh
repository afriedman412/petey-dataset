#!/bin/bash
# Probe experiment (2026-11-23): fill the second box (petey-probe) from petey-train, box to box, nothing from the
# laptop but the small scripts. A throwaway key made on petey-probe is trusted by petey-train for the copy only,
# then removed from both; the temporary SSH rule for petey-probe's address comes off petey-train's security group
# at the end. Copies the val + test key pages (+ manifest) and the manual-only seed-1 checkpoint, then starts
# probe_box.sh on petey-probe (which stops that box when done).
#
#     bash runs/training/probe_2026-11-23/probe_copy.sh
set -eu
K=~/.ssh/benchmark-m4.pem; P=18.191.14.115; T=3.17.141.20     # petey-probe, petey-train (public: the rule is by address)
HERE=$(cd "$(dirname "$0")" && pwd)
on_p() { ssh -n -o BatchMode=yes -i $K ubuntu@$P "$@"; }
on_t() { ssh -o BatchMode=yes -i $K ubuntu@$T "$@"; }
in_p() { ssh -o BatchMode=yes -i $K ubuntu@$P "$@"; }                # reads stdin
cleanup() {
  on_t "sed -i '/ probe-temp\$/d' ~/.ssh/authorized_keys" < /dev/null || true
  on_p 'rm -f ~/.ssh/probe_temp ~/.ssh/probe_temp.pub' || true
  aws ec2 revoke-security-group-ingress --region us-east-2 --group-id sg-027708213014579b7 \
    --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$P/32}]" > /dev/null || true
  echo "cleaned up: temp key removed, SSH rule revoked"
}
trap cleanup EXIT
on_p 'sudo mkdir -p /data/probe/pages && sudo chown -R ubuntu /data && rm -f ~/.ssh/probe_temp*; ssh-keygen -q -t ed25519 -N "" -C probe-temp -f ~/.ssh/probe_temp'
on_p 'cat ~/.ssh/probe_temp.pub' | on_t 'cat >> ~/.ssh/authorized_keys'
on_t 'python3 -c "
import json
m = json.load(open(\"/data/build/key_pages/manifest.json\"))
print(\"manifest.json\"); [print(x[\"pid\"] + \".jpg\") for x in m if x[\"side\"] in (\"val\", \"test\")]" > /tmp/probe_pages.txt' < /dev/null
on_t 'cat /tmp/probe_pages.txt' < /dev/null | in_p 'cat > /tmp/probe_pages.txt'
S="ssh -o StrictHostKeyChecking=accept-new -i ~/.ssh/probe_temp"
on_p "rsync -aL -e '$S' --files-from=/tmp/probe_pages.txt ubuntu@$T:/data/build/key_pages/ /data/probe/pages/ && \
      rsync -a -e '$S' ubuntu@$T:/data/out_build_s1/ours/checkpoint_best_total.pth /data/probe/ours_s1.pth && \
      echo pages \$(ls /data/probe/pages | wc -l) && ls -la /data/probe/ours_s1.pth"
rsync -a -e "ssh -i $K" $HERE/probe_feats.py $HERE/probe_fit.py $HERE/regions.json $HERE/probe_box.sh ubuntu@$P:/data/probe/
on_p 'nohup /data/probe/probe_box.sh > /data/probe/box.nohup 2>&1 < /dev/null & sleep 3; cat /data/probe/out/box.log'
