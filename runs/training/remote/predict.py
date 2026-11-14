"""Step 6 (remote half) of docs/PLAN_TRAINING_RUN_2026-11-09.md: a fine-tuned checkpoint over the benchmark key's val
and test pages (runs/training/v1/key_pages, rendered by test_pages.py), every box down to a low score, written in the
benchmark scorer's shape in page points: <out>/predictions/<name>_all/<page id>.json
{"fields": [{"id", "kind": "text", "score", "rect"}], "groups": []}. The cut-off is chosen at home on the val side
(cut_and_score.py); nothing here looks at the key.

    python predict.py --checkpoint /data/out/ours/checkpoint_best_total.pth --name rfdetr_ours --data /data/v1 --out /data/out
"""
import argparse, json, time
from pathlib import Path
from PIL import Image

LOW = 0.05

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resolution", type=int, default=576)
    ap.add_argument("--classes", type=int, default=1, help="3: the box's class becomes its kind (0 text, 1 choice, 2 printed)")
    ap.add_argument("--pids", help="a JSON list of page ids: only these key pages (a fold's held-out pages)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from rfdetr import RFDETRMedium
    model = RFDETRMedium(pretrain_weights=a.checkpoint, num_classes=a.classes, resolution=a.resolution, device=a.device)
    KIND = {0: "text", 1: "choice", 2: "printed"}   # rfdetr numbers the classes from 0 (2026-11-14: 1-3 was wrong)
    kp = Path(a.data) / "key_pages"
    man = json.load((kp / "manifest.json").open())
    if a.pids:
        want = set(json.load(open(a.pids))); man = [m for m in man if m["pid"] in want]
    dst = Path(a.out) / "predictions" / f"{a.name}_all"
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, m in enumerate(man):
        img = Image.open(kp / f"{m['pid']}.jpg").convert("RGB")
        d = model.predict(img, threshold=LOW)
        s, (ox, oy) = m["scale"], m["origin"]
        cls = d.class_id if d.class_id is not None else [0] * len(d.confidence)
        fields = [{"id": f"w{j}", "kind": KIND.get(int(k), "text") if a.classes > 1 else "text", "score": round(float(c), 4),
                   "rect": [round(float(b[0]) / s + ox, 2), round(float(b[1]) / s + oy, 2), round(float(b[2]) / s + ox, 2), round(float(b[3]) / s + oy, 2)]}
                  for j, (b, c, k) in enumerate(zip(d.xyxy, d.confidence, cls))]
        json.dump({"fields": fields, "groups": [], "side": m["side"]}, (dst / f"{m['pid']}.json").open("w"))
        if i % 100 == 0:
            print(i, f"{time.time() - t0:.0f}s", flush=True)
    print("done", len(man), "pages", f"{time.time() - t0:.0f}s")
