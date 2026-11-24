"""A checkpoint over the bulk pages of a dataset build (labels/bulk.jsonl and their images), for the signature pass
(Andrew, 2026-11-23: find the signature lines publishers drew no box on; "lets just do both and see how it does": a
manual-only three-class teacher's printed boxes beside FFDNet's). Only boxes the model calls printed are kept (class 2)
from a low score, in page points, one JSON lines file: {pid, boxes: [[x0, y0, x1, y1, score], ...]}.

The images are the build's painted ones (FFDNet's areas white), run as they are: a signature line painted out is among
FFDNet's candidates instead (the painted areas are FFDNet's leftover boxes).

    python predict_bulk.py --checkpoint CKPT --build /data/build --out /data/out/teacher_bulk.jsonl
"""
import argparse, json, time
from pathlib import Path
from PIL import Image

LOW = 0.1

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resolution", type=int, default=1120)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from rfdetr import RFDETRMedium
    model = RFDETRMedium(pretrain_weights=a.checkpoint, num_classes=3, resolution=a.resolution, device=a.device)
    build = Path(a.build)
    rows = [json.loads(l) for l in (build / "labels" / "bulk.jsonl").open()]
    out = Path(a.out)
    done = {json.loads(l)["pid"] for l in out.open()} if out.exists() else set()
    t0 = time.time()
    with out.open("a") as f:
        for i, r in enumerate(rows, 1):
            if r["pid"] in done:
                continue
            d = model.predict(Image.open(build / r["img"]).convert("RGB"), threshold=LOW)
            s, (ox, oy) = r["scale"], r["origin"]
            cls = d.class_id if d.class_id is not None else [0] * len(d.confidence)
            boxes = [[round(float(b[0]) / s + ox, 2), round(float(b[1]) / s + oy, 2), round(float(b[2]) / s + ox, 2),
                      round(float(b[3]) / s + oy, 2), round(float(c), 4)]
                     for b, c, k in zip(d.xyxy, d.confidence, cls) if int(k) == 2]
            f.write(json.dumps({"pid": r["pid"], "boxes": boxes}) + "\n")
            if i % 1000 == 0:
                print(i, f"{time.time() - t0:.0f}s", flush=True)
    print("done", len(rows), f"{time.time() - t0:.0f}s")
