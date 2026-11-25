"""Fine-tune RF-DETR (medium) on one arm of a dataset build's COCO files, on the remote GPU box
(docs/PLAN_TRAINING_RUN_2026-11-09.md step 5; the build: petey_dataset.build, 2026-11-22).

    python train.py --arm ours --data <build> --out /data/out [--weights rf-detr-medium.pth] [--epochs 15] [--batch 8]
                    [--grad-accum 2] [--lr 1e-4] [--resolution 576] [--classes 1|3|4] [--aug none|speckle_noise|...]
                    [--num-queries 300] [--score-val <build> --val-pids <json>] [--device cuda] [--workers 4]

--weights FFDetr downloads jbarrow/FFDetr from the Hugging Face hub (needs no token); a path takes a local checkpoint;
"rf-detr-medium.pth" is the plain COCO-pretrained start. Checkpoints and the log land in <out>/<arm>/ (rfdetr writes
checkpoint_best_total.pth, checkpoint_best_ema.pth, checkpoint_best_regular.pth, metrics.csv). --resume carries a run
on. Needs: pip install "rfdetr[train]" (1.12.0 on the boxes: the PyTorch Lightning stack).

--classes 4 (2026-11-24): text / choice / printed and a text group's outline (the build made with --classes 4).

--num-queries N (2026-11-24; TODO "The detector's 300-box cap"): N detection slots a page instead of the 300 the
COCO weights come with; the start checkpoint is copied with each group's 300 pretrained slots kept and the extra
ones copies of them with a little noise (`tiled_weights`), and prediction keeps up to N boxes (num_select).

--score-val <build> (2026-11-24; TODO "Pick checkpoints and stop training by our own score"): after each pass from
--score-from on, the EMA weights are saved (<out>/<arm>/ours_ep<N>.pth) and scored on the val side in the background
(predict.py on --val-pids, then score_val.py: fields-found F1 at the best cut, our scorer); the best pass is kept as
checkpoint_best_ours.pth, and the run stops when --score-patience scored passes bring no gain. rfdetr's own
mAP early stopping is off then. One pass of lag: a pass's score is read at the end of the next.
"""
import argparse, json, shutil, subprocess, sys, time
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
COCO_QUERIES = 300
GROUP_DETR = 13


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
    cached = Path.home() / ".roboflow" / "models" / name          # where rfdetr 1.12 keeps a hosted model's file
    return str(cached) if not Path(name).exists() and cached.exists() else name


def _arg(args, k):
    return args.get(k) if isinstance(args, dict) else getattr(args, k, None)


def tiled_weights(path: str, nq: int, out_dir: Path) -> str:
    """A copy of the start checkpoint with `nq` query slots a group: the pretrained slots kept as they are, the extra
    ones copies of them with 1% noise (rfdetr loads a bigger query count only when the tensors already have it)."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd, args = ck["model"], ck.get("args")
    q0 = int(_arg(args, "num_queries") or COCO_QUERIES) if args is not None else COCO_QUERIES
    g = int(_arg(args, "group_detr") or GROUP_DETR) if args is not None else GROUP_DETR
    for k in ("refpoint_embed.weight", "query_feat.weight"):
        w = sd[k]
        if w.shape[0] != q0 * g:
            raise SystemExit(f"{k}: {tuple(w.shape)} is not {q0} queries x {g} groups")
        per = w.view(g, q0, -1)
        new = per.repeat(1, -(-nq // q0), 1)[:, :nq].clone()
        noise = torch.randn_like(new) * float(new.std()) * 0.01
        noise[:, :q0] = 0
        sd[k] = (new + noise).reshape(g * nq, -1).contiguous()
    if isinstance(args, dict):
        args["num_queries"] = nq
    elif args is not None:
        setattr(args, "num_queries", nq)
    out = Path(out_dir) / f"start_q{nq}.pth"
    torch.save(ck, out)
    return str(out)


def our_score(a, out: Path):
    """The Lightning callback behind --score-val (see the module doc)."""
    import pytorch_lightning as pl
    import torch
    here = Path(__file__).resolve().parent
    sdir = out / "score"
    sdir.mkdir(parents=True, exist_ok=True)
    nsel = max(a.num_queries, a.num_select)

    class OurScore(pl.Callback):
        def __init__(self):
            self.best, self.best_file, self.since, self.pending = -1.0, None, 0, None
            self.log_path = out / "ours_scores.jsonl"     # not `log`: Lightning callbacks have a log method

        @staticmethod
        def _ema(trainer, pl_module):
            for cb in trainer.callbacks:
                g = getattr(cb, "get_ema_model_state_dict", None)
                if callable(g) and (sd := g()) is not None:
                    return sd
            return {k: v.detach().clone() for k, v in pl_module.model.state_dict().items()}

        def _launch(self, ep, trainer, pl_module):
            ck, name = out / f"ours_ep{ep}.pth", f"ours_ep{ep}"
            torch.save({"model": self._ema(trainer, pl_module), "args": {"num_queries": a.num_queries, "group_detr": GROUP_DETR}}, ck)
            cmd = (f"{sys.executable} {here / 'predict.py'} --checkpoint {ck} --name {name} --data {a.score_val} --out {sdir} "
                   f"--resolution {a.resolution} --pids {a.val_pids} --classes {a.classes} --num-select {nsel} "
                   f"> {sdir}/predict_{name}.log 2>&1 && PYTHONPATH={a.dataset_root} {a.score_python} {here / 'score_val.py'} "
                   f"--pred {sdir}/predictions/{name}_all --key {a.score_val}/key --pids {a.val_pids} --out {sdir}/{name}.json "
                   f"> {sdir}/score_{name}.log 2>&1")
            self.pending = (ep, ck, subprocess.Popen(cmd, shell=True), time.time())

        def _collect(self, trainer):
            if not self.pending:
                return
            ep, ck, proc, t0 = self.pending
            proc.wait()
            self.pending = None
            f = sdir / f"ours_ep{ep}.json"
            rec = {"pass": ep + 1, "scoring_s": round(time.time() - t0)}
            if not f.exists():
                rec["error"] = "no score (see score/*.log)"
            else:
                r = json.loads(f.read_text())
                rec.update({k: v for k, v in r.items() if k != "by_cut"})
                if r["f1"] > self.best:
                    self.best, self.since, rec["best"] = r["f1"], 0, True
                    shutil.copy(ck, out / "checkpoint_best_ours.pth")
                    if self.best_file and self.best_file != ck:
                        self.best_file.unlink(missing_ok=True)
                    self.best_file = ck
                else:
                    self.since += 1
            if ck != self.best_file:
                ck.unlink(missing_ok=True)
            with self.log_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[ours] {rec}", flush=True)
            if self.since >= a.score_patience and trainer is not None:
                print(f"[ours] stopping: no gain in {self.since} scored passes (best F1 {self.best:.4f})", flush=True)
                trainer.should_stop = True

        def on_validation_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            self._collect(trainer)
            if trainer.current_epoch + 1 >= a.score_from and not trainer.should_stop:
                self._launch(trainer.current_epoch, trainer, pl_module)

        def on_fit_end(self, trainer, pl_module):
            self._collect(None)
            (out / "ours_best.json").write_text(json.dumps({"best_f1": self.best, "best_file": str(self.best_file)}))

    cb = OurScore()
    import rfdetr.training as T
    orig = T.build_trainer

    def patched(tc, mc, **kw):
        kw.setdefault("extra_callbacks", [cb])
        return orig(tc, mc, **kw)
    T.build_trainer = patched
    return cb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="ours | both | fold0..fold6 (any folder under <data>/coco)")
    ap.add_argument("--data", required=True, help="the build folder (holds coco/<arm>)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="FFDetr")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--resolution", type=int, default=576)
    ap.add_argument("--classes", type=int, default=1, help="3: text / choice / printed; 4: plus a text group's outline (2026-11-24)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=4, help="the g6e.xlarge has 4 vCPUs")
    ap.add_argument("--aug-backend", default="kornia", help="kornia = augmentation on the GPU (the 4-core box is CPU-bound with cpu)")
    ap.add_argument("--patience", type=int, default=5, help="rfdetr's early stopping on mAP (off under --score-val)")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases (WANDB_API_KEY or ~/.netrc on the box)")
    ap.add_argument("--project", default="petey-detector")
    ap.add_argument("--resume", default=None, help="a checkpoint to carry on from (--epochs counts the total)")
    ap.add_argument("--aug", default="default", choices=sorted(AUG), help="training image damage (see AUG); default = rfdetr's flip")
    ap.add_argument("--seed", type=int, default=None, help="recorded in run.json; rfdetr leaves runs unseeded without it")
    ap.add_argument("--num-queries", type=int, default=COCO_QUERIES, help="detection slots a page (the box cap)")
    ap.add_argument("--num-select", type=int, default=COCO_QUERIES, help="boxes kept a page at prediction")
    ap.add_argument("--score-val", default=None, help="a build: score each pass on its val side with our scorer, keep / stop by it")
    ap.add_argument("--val-pids", default=None, help="JSON list of the val page ids to score (--score-val)")
    ap.add_argument("--score-from", type=int, default=6, help="first pass scored (--score-val)")
    ap.add_argument("--score-patience", type=int, default=5, help="scored passes without gain before stopping")
    ap.add_argument("--score-python", default=str(Path.home() / "venv_build/bin/python"), help="the python with petey_dataset's deps")
    ap.add_argument("--dataset-root", default="/data/ds", help="the petey-dataset checkout (PYTHONPATH for the scorer)")
    a = ap.parse_args()
    from rfdetr import RFDETRMedium
    if AUG[a.aug] and "SaltAndPepper" in AUG[a.aug]:        # light, medium, speckle_noise (2026-11-24: speckle_noise was left out)
        register_speckle()
    out = Path(a.out) / a.arm
    out.mkdir(parents=True, exist_ok=True)
    w = weights(a.weights)
    extra = {}
    if a.num_queries != COCO_QUERIES:
        w = tiled_weights(w, a.num_queries, out)
        extra = {"num_queries": a.num_queries, "num_select": max(a.num_queries, a.num_select)}
    cb = our_score(a, out) if a.score_val else None
    model = RFDETRMedium(pretrain_weights=w, num_classes=a.classes, resolution=a.resolution, **extra)
    t0 = time.time()
    model.train(dataset_dir=str(Path(a.data) / "coco" / a.arm), epochs=a.epochs, batch_size=a.batch,
                grad_accum_steps=a.grad_accum, lr=a.lr, output_dir=str(out), device=a.device, num_workers=a.workers,
                early_stopping=not a.score_val, early_stopping_patience=a.patience, tensorboard=False, wandb=a.wandb,
                project=a.project, augmentation_backend=a.aug_backend, resume=a.resume, aug_config=AUG[a.aug], seed=a.seed,
                run=f"{a.arm}-{a.aug}-{time.strftime('%m%d-%H%M')}",
                notes={"arm": a.arm, "weights": a.weights, "aug": a.aug, "data": a.data})
    json.dump({"arm": a.arm, "weights": w, "epochs": a.epochs, "batch": a.batch, "grad_accum": a.grad_accum, "lr": a.lr,
               "resolution": a.resolution, "aug": a.aug, "aug_config": AUG[a.aug], "seed": a.seed, "classes": a.classes,
               "num_queries": a.num_queries, "score_val": a.score_val, "score_from": a.score_from,
               "score_patience": a.score_patience, "best_ours": (cb.best if cb else None),
               "seconds": round(time.time() - t0)}, (out / "run.json").open("w"), indent=1)
    print("done", a.arm, f"{(time.time() - t0) / 3600:.1f} h")
