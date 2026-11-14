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

## Training set v2 (2026-11-12)

A second set beside v1, chosen with `TRAINING_SET=v2` for export.py, coco.py and test_pages.py (v1 stays the default).
v2's own pages (your forms, the key pages) are exported fresh; its scraped pages are v1's, filtered
(`bulk_screen_2026-11-12/wild_v2.py`), and `v2/images/wild` is a relative link to `../../v1/images/wild`, so the painted
images on the box serve both sets. Build the COCO files at home (coco.py reads the screen's decide.json), then:

    COPYFILE_DISABLE=1 tar czf v2.tgz v2        # from runs/training: 1.2 GB, the link travels as a link
    scp v2.tgz <box>:/data/ && ssh <box> 'cd /data && tar xzf v2.tgz'
    scp remote/v2_both.sh <box>:~ && ssh <box> 'nohup ~/v2_both.sh > /data/out/v2_both.nohup 2>&1 < /dev/null &'

`v2_both.sh` trains the both arm from COCO weights at 1120 px (the L4's settings), predicts the new model and the
previous COCO-start model on `v2/key_pages`, then stops the box 45 minutes later. The L4 takes about 65 minutes an
epoch for v2's 41,076 images. To stop a run, kill its python processes by id: `pkill -f` on the run's own command
line also matches the ssh command that carries it.

RF-DETR's early stopping (patience 5) watches mAP, not the F1 we report: the three-class run stopped after pass 21 on
a mAP best at pass 16 while val F1 was still level (2026-11-14). `checkpoint_best_total.pth` is the mAP best.

Nothing here is started without Andrew: paid compute.
