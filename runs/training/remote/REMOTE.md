# Training on a remote GPU (Andrew, 2026-11-09: "do the actual training on a remote GPU or similar, not locally")

What goes up: `runs/training/v1/` (images/, coco/ with its symlinks, key_pages/) as one tar:

    tar czf v1.tgz -C /Users/user/Documents/code/petey-dataset/runs/training v1      # size in RESULTS doc
    scp v1.tgz <box>:/data/   or   aws s3 cp v1.tgz s3://<bucket>/training/         # then on the box: tar xzf

The box: Ubuntu + CUDA, one 24 GB GPU is enough for RF-DETR medium at 576 px, batch 8 (g5.xlarge A10G ~ $1/h,
g6e.xlarge L40S ~ $1.9/h; an A100 / H100 is 3-4x faster an epoch, pick by wall time wanted). Setup:

    python -m venv venv && . venv/bin/activate
    pip install "rfdetr[train]" huggingface_hub pillow
    cp remote/train.py remote/predict.py .

Runs, cheapest first (measure the first epoch's time ~2 minutes in before deciding the rest; see RESULTS doc for
image counts an arm):

    python train.py --arm ours --data /data/v1 --out /data/out                 # small: the control, first number
    python train.py --arm both --data /data/v1 --out /data/out                 # the candidate (ours + scraped)
    python predict.py --checkpoint /data/out/ours/checkpoint_best_total.pth --name rfdetr_ours --data /data/v1 --out /data/out
    python predict.py --checkpoint /data/out/both/checkpoint_best_total.pth --name rfdetr_both --data /data/v1 --out /data/out

Back home: `/data/out/predictions/` and each arm's `log.txt` + `run.json` into
`petey-dataset/runs/benchmark/predictions/` and `runs/training/remote_out/`, then `cut_and_score.py` picks the cut on
the val side and scores the test side once per arm with `eval/benchmark_score.py`.

Nothing here is started without Andrew: paid compute.
