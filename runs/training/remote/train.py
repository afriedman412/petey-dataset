"""Step 5 of docs/PLAN_TRAINING_RUN_2026-11-09.md, on the remote GPU box: fine-tune RF-DETR (medium, the size FFDETR
is) from FFDETR's weights on one data arm of runs/training/v1/coco (ours | both; a wild-only arm was dropped, Andrew 2026-11-09), one class "field".

    python train.py --arm ours --data /data/v1 --out /data/out [--weights FFDetr] [--epochs 15] [--batch 8]
                    [--grad-accum 2] [--lr 1e-4] [--resolution 576] [--device cuda] [--workers 4] [--aug-backend kornia]

--weights FFDetr downloads jbarrow/FFDetr from the Hugging Face hub (needs no token); a path takes a local checkpoint;
"rf-detr-medium.pth" is the plain COCO-pretrained start. --wandb logs the run to Weights & Biases (project
petey-detector, run <arm>-<time>). Checkpoints and the log land in <out>/<arm>/ (rfdetr writes
checkpoint_best_total.pth, checkpoint_best_ema.pth, checkpoint_best_regular.pth and log.txt). --resume <out>/<arm>/
checkpoint.pth carries a finished run on to --epochs in total (the learning rate is flat until epoch 100). Needs: pip install
"rfdetr[train]" huggingface_hub (the commonforms venv at home has rfdetr 1.11 / 2.14; either runs this).
"""
import argparse, json, time
from pathlib import Path

# --aug (2026-11-21, Andrew: no mirroring; "small tilts, speckle and noise", amounts chosen on val by pilot runs).
# "default" = rfdetr's own (a left-right flip of half the pages); the others never flip. Noise std is on the 0-1 image
# (10/255 = 0.04, 20/255 = 0.08); speckle is the share of pixels; levels from the 11-21 robustness test, where damage
# starts to cost at about 1 degree, 0.5% speckle and heavy noise.
AUG = {
    "default": None,
    "none": {},
    "light": {"Rotate": {"limit": 0.5, "p": 0.25}, "GaussNoise": {"std_range": (0.04, 0.04), "p": 0.25},
              "SaltAndPepper": {"amount": (0.002, 0.005), "p": 0.25}},
    "medium": {"Rotate": {"limit": 1.0, "p": 0.33}, "GaussNoise": {"std_range": (0.08, 0.08), "p": 0.33},
               "SaltAndPepper": {"amount": (0.004, 0.01), "p": 0.33}},
    # the pilots' pick (2026-11-21 results: speckle +3 to +7 on damaged val pages at no clean cost, tilt -3 to -4):
    # medium's noise and speckle, no tilt, no flip; the next full train's setting (Andrew, 2026-11-23)
    "speckle_noise": {"GaussNoise": {"std_range": (0.08, 0.08), "p": 0.33},
                      "SaltAndPepper": {"amount": (0.004, 0.01), "p": 0.33}},
}


def register_speckle():
    """rfdetr's GPU (Kornia) backend has no salt-and-pepper key: add one backed by K.RandomSaltAndPepperNoise."""
    import rfdetr.datasets.kornia_transforms as kt
    def make(params):
        from kornia.augmentation import RandomSaltAndPepperNoise
        return RandomSaltAndPepperNoise(amount=tuple(params.get("amount", (0.002, 0.005))), salt_vs_pepper=(0.5, 0.5),
                                        p=params.get("p", 0.5))
    kt._REGISTRY.setdefault("SaltAndPepper", make)


def weights(name: str) -> str:
    if name.lower() == "ffdetr":
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id="jbarrow/FFDetr", filename="FFDetr.pth")
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="ours | both | fold0..fold4 (any folder under <data>/coco)")
    ap.add_argument("--data", required=True, help="the v1 folder (holds coco/<arm>)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="FFDetr")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--resolution", type=int, default=576)
    ap.add_argument("--classes", type=int, default=1, help="3: text / choice / printed (coco.py with CLASSES=3, 2026-11-13)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=4, help="the g6e.xlarge has 4 vCPUs")
    ap.add_argument("--aug-backend", default="kornia", help="kornia = augmentation on the GPU (the 4-core box is CPU-bound with cpu)")
    ap.add_argument("--patience", type=int, default=5, help="early stopping on the valid metric")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases (WANDB_API_KEY or ~/.netrc on the box)")
    ap.add_argument("--project", default="petey-detector")
    ap.add_argument("--resume", default=None, help="a checkpoint.pth to carry on from (--epochs counts the total)")
    ap.add_argument("--aug", default="default", choices=sorted(AUG), help="training image damage (see AUG); default = rfdetr's flip")
    ap.add_argument("--seed", type=int, default=None, help="recorded in run.json; rfdetr leaves runs unseeded without it")
    a = ap.parse_args()
    from rfdetr import RFDETRMedium
    if a.aug in ("light", "medium"):
        register_speckle()
    out = Path(a.out) / a.arm
    out.mkdir(parents=True, exist_ok=True)
    w = weights(a.weights)
    model = RFDETRMedium(pretrain_weights=w, num_classes=a.classes, resolution=a.resolution)
    t0 = time.time()
    model.train(dataset_dir=str(Path(a.data) / "coco" / a.arm), epochs=a.epochs, batch_size=a.batch,
                grad_accum_steps=a.grad_accum, lr=a.lr, output_dir=str(out), device=a.device, num_workers=a.workers,
                early_stopping=True, early_stopping_patience=a.patience, tensorboard=False, wandb=a.wandb, project=a.project,
                augmentation_backend=a.aug_backend, resume=a.resume, aug_config=AUG[a.aug], seed=a.seed,
                run=f"{a.arm}-{a.aug}-{time.strftime('%m%d-%H%M')}",
                notes={"arm": a.arm, "weights": a.weights, "aug": a.aug, "data": a.data})
    json.dump({"arm": a.arm, "weights": w, "epochs": a.epochs, "batch": a.batch, "grad_accum": a.grad_accum, "lr": a.lr,
               "resolution": a.resolution, "aug": a.aug, "aug_config": AUG[a.aug], "seed": a.seed,
               "seconds": round(time.time() - t0)}, (out / "run.json").open("w"), indent=1)
    print("done", a.arm, f"{(time.time() - t0) / 3600:.1f} h")
