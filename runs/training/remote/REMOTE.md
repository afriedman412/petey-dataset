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

## Training from a dataset build (2026-11-23)

The data comes from a dataset build of one commit (`scripts/build_dataset.py`, petey/docs/PLAN_DATASET_BUILD_2026-11-22.md),
not from the hand-made v1 / v2 exports. The box builds it itself: `petey-train` has the instance role
`petey-train-pdfs-read` (read and list on the PDF bucket only), so it pulls the PDFs straight from S3.

Once a box (repeat for a fresh one; `petey-train` has both already):

    rsync -a .git/ <box>:/data/ds/.git/ && ssh <box> 'cd /data/ds && rm -f .git/index && git reset -q --hard <commit>'
    ssh <box> 'python3.12 -m venv ~/venv_build && ~/venv_build/bin/pip install pyyaml pymupdf==1.28.2 numpy scipy \
        pillow==12.3.0 pot boto3 opencv-python-headless==5.0.0.93'

A run (the bulk + manual one; `bulk_chain.sh` syncs the PDFs, builds with `--bulk`, trains the `both` arm, predicts
val + test and stops the box; a failed step stops it too, and `/data/out/bulk_chain.log` says which):

    scp bulk_chain.sh train_build.sh <box>:~ && ssh <box> 'nohup ~/bulk_chain.sh <commit> > /data/out/bulk_chain.nohup 2>&1 < /dev/null &'

A manual-only run on a build already on the box: `~/train_build.sh <seed> ours <build folder>`. Predictions land in
`/data/out/predictions/rfdetr_build_<arm>_s<seed>_all` (the manual-only run of 11-23: `rfdetr_build_s<seed>_all`);
bring them home into `runs/benchmark/predictions/` and score with `runs/training/build_eval.py --names ...`.

The box gets a new public IP each time it starts: look it up (`aws ec2 describe-instances`) and add the SSH rule for
this Mac's address. To stop a run, kill its processes by id: `pkill -f` on a script's name also matches the ssh
command that carries it.

## Resolution test, manual only (2026-11-23)

Andrew: "a manual-only experiment to evaluate training at an even higher resolution than we are currently using".
The 11-23 manual-only recipe on build f3b20fb1 at 1344 and 1568 px against the two 1120 px seeds (89.1 / 88.8 on the
by-side test); only the resolution changes (batch 2 x 8 still fits the L4: 1120 used about 7 GB). The pages are 144 dpi
(1224 x 1584 for letter), so 1568 is about their full height; past that needs a build rendered at a higher dpi. Box
`petey-res` (g6.xlarge, launched for it). Its data comes from the box that has it, not from the Mac (the security
group lets its members reach each other): petey-train's /data/build (f3b20fb1) rsynced to /data/f3b20fb1 over the private
IP, then checked against the home build by checksum. setup.sh's pip pulls a newer torch: pin it to petey-train's.

    scp setup.sh train.py predict.py res_chain.sh <box>:~ && ssh <box> 'bash ~/setup.sh && ~/venv/bin/pip install -q \
        torch==2.7.0 torchvision==0.22.0 rfdetr==1.12.0 kornia==0.9.0 transformers==5.22.2'
    ssh -A petey-train 'rsync -a /data/build/ ubuntu@<box private ip>:/data/f3b20fb1/'
    ssh <box> 'nohup ~/res_chain.sh /data/f3b20fb1 "1344 1" "1568 1" "1344 2" "1568 2" > /data/out/res_chain.nohup 2>&1 < /dev/null &'
    runs/training/res_watch.sh <ip> "1344 1" "1568 1" "1344 2" "1568 2"     # at home: pulls and scores each -> res_results.txt

Predictions: `rfdetr_build_r<res>_s<seed>_all`; checkpoints `remote_out/res_f3b20fb1/r<res>_s<seed>/`.

## Painting on / off, short test (2026-11-23 / 24)

Andrew: test dropping the bulk painting "in a way that doesn't involve the 17-hour training run". Two arms on
petey-probe (g5.xlarge, A10G): the manual train pages plus the same 8,003 bulk pages, painted (build 89386fa0's own
images) or rendered again with no paint; 6 passes, seed 1, one after the other (~2.3 h each). Scripts and results in
`runs/training/paint_test_2026-11-23/` (paint_copy.sh fills the box from petey-train; paint_render.py, paint_box.sh on
the box; paint_watch.sh + paint_eval.py at home -> results.txt). Result: F1 88.5 both, recall +0.6 without painting;
painting is out of the build (77c343e1).

Two things that bit: a box script whose stop step is `sleep 1800; shutdown` shuts the box down the moment the sleep is
killed (kill the script's own process first), and the probe box's venv needed `"rfdetr[train,loggers]==1.12.0"` (with
the torch 2.7.0 pins) before train.py would run. With a VPN on, the Mac's address rotates and the SSH rules refuse it.
