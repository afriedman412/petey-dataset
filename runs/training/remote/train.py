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
    a = ap.parse_args()
    from rfdetr import RFDETRMedium
    out = Path(a.out) / a.arm
    out.mkdir(parents=True, exist_ok=True)
    w = weights(a.weights)
    model = RFDETRMedium(pretrain_weights=w, num_classes=a.classes, resolution=a.resolution)
    t0 = time.time()
    model.train(dataset_dir=str(Path(a.data) / "coco" / a.arm), epochs=a.epochs, batch_size=a.batch,
                grad_accum_steps=a.grad_accum, lr=a.lr, output_dir=str(out), device=a.device, num_workers=a.workers,
                early_stopping=True, early_stopping_patience=a.patience, tensorboard=False, wandb=a.wandb, project=a.project,
                augmentation_backend=a.aug_backend, resume=a.resume,
                run=f"{a.arm}-{time.strftime('%m%d-%H%M')}",
                notes={"arm": a.arm, "weights": a.weights, "data": "petey training v1 2026-11-09"})
    json.dump({"arm": a.arm, "weights": w, "epochs": a.epochs, "batch": a.batch, "grad_accum": a.grad_accum, "lr": a.lr,
               "resolution": a.resolution, "seconds": round(time.time() - t0)}, (out / "run.json").open("w"), indent=1)
    print("done", a.arm, f"{(time.time() - t0) / 3600:.1f} h")
