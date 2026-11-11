#!/bin/bash
# Finishes the k-fold from home, any time after the box has stopped itself: starts the instance, waits for SSH (the
# security group must allow this Mac's current IP: it adds a rule), pulls the predictions and checkpoints, stops the
# the both-1120 predictions too, scores (kfold_eval.py, WITH Jev: identical to the other hybrids). Results:
# runs/training/kfold_results.txt. Safe to rerun. The box is not stopped.
set -u
ID=i-0b144208da1d3f0fb; SG=sg-027708213014579b7; K=~/.ssh/benchmark-m4.pem; T=/Users/user/Documents/code/petey-dataset/runs/training
ME=$(curl -s --max-time 10 ifconfig.me); aws ec2 authorize-security-group-ingress --group-id $SG --protocol tcp --port 22 --cidr $ME/32 >/dev/null 2>&1
S=$(aws ec2 describe-instances --instance-ids $ID --query 'Reservations[0].Instances[0].State.Name' --output text)
if [ "$S" != "running" ]; then
  until [ "$S" = "stopped" ]; do sleep 15; S=$(aws ec2 describe-instances --instance-ids $ID --query 'Reservations[0].Instances[0].State.Name' --output text); done
  aws ec2 start-instances --instance-ids $ID >/dev/null
  until aws ec2 describe-instances --instance-ids $ID --query 'Reservations[0].Instances[0].State.Name' --output text | grep -q running; do sleep 10; done
fi
IP=$(aws ec2 describe-instances --instance-ids $ID --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
until ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 -o BatchMode=yes -i $K ubuntu@$IP true 2>/dev/null; do sleep 10; done
echo "box $IP up $(date)" > $T/kfold_results.txt
ssh -i $K ubuntu@$IP 'cat /data/out/kfold.log' >> $T/kfold_results.txt
for k in 0 1 2 3 4; do
  mkdir -p /Users/user/Documents/code/petey-dataset/runs/benchmark/predictions/rfdetr_fold${k}_all $T/remote_out/fold$k
  rsync -a -e "ssh -i $K" ubuntu@$IP:/data/out/predictions/rfdetr_fold${k}_all/ /Users/user/Documents/code/petey-dataset/runs/benchmark/predictions/rfdetr_fold${k}_all/
  rsync -a -e "ssh -i $K" ubuntu@$IP:/data/out_kfold/fold$k/metrics.csv ubuntu@$IP:/data/out_kfold/fold$k/run.json ubuntu@$IP:/data/out_kfold/fold$k/checkpoint_best_total.pth $T/remote_out/fold$k/ 2>/dev/null
done
mkdir -p /Users/user/Documents/code/petey-dataset/runs/benchmark/predictions/rfdetr_both_1120_all $T/remote_out/both_1120
rsync -a -e "ssh -i $K" ubuntu@$IP:/data/out/predictions/rfdetr_both_1120_all/ /Users/user/Documents/code/petey-dataset/runs/benchmark/predictions/rfdetr_both_1120_all/ 2>/dev/null
rsync -a -e "ssh -i $K" ubuntu@$IP:/data/out_1120/both/metrics.csv ubuntu@$IP:/data/out_1120/both/run.json ubuntu@$IP:/data/out_1120/both/checkpoint_best_total.pth $T/remote_out/both_1120/ 2>/dev/null
# the box is left running (Andrew, 2026-11-10: "I don't care about the box stopping"); stop it by hand when done with it
cd /Users/user/Documents/code/petey && PYTHONPATH=.:eval venv/bin/python $T/kfold_eval.py >> $T/kfold_results.txt 2>&1
echo "scoring done $(date)" >> $T/kfold_results.txt
