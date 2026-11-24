"""Text ablation, detector pass (2026-11-23): one detector over one version's page images (text_ablate.py output:
<abl>/<version>/*.jpg + manifest.json), every box down to LOW with its score, in the benchmark scorer's shape in page
points: <out>/<model>/<version>/<pid>.json {"fields": [{"id", "kind", "score", "rect"}], "groups": []}.

    ours_s1   manual-only RF-DETR (build f3b20fb1 seed 1), 1120 px, as remote/predict.py runs it
    both_s1   bulk + manual RF-DETR (build 89386fa0 seed 1), same
    ffdetr    jbarrow/FFDetr, same settings
    ffdnet    jbarrow/FFDNet-L (YOLO), as the benchmark ran it: imgsz 1600, test-time augment, NMS iou 0.1
    3c        our three-class RF-DETR (text / choice / printed; 2026-11-13 run, remote_out/3c_e30): the box keeps its type

    python ablate_predict.py --model ours_s1 --ckpt ours_s1.pth --abl abl --version orig --out preds
"""
import argparse, json, time
from pathlib import Path

from PIL import Image

LOW = 0.05
KIND = {0: "text", 1: "choice", 2: "printed"}   # rfdetr numbers the classes from 0


def to_points(b, m):
    s, (ox, oy) = m["scale"], m["origin"]
    return [round(float(b[0]) / s + ox, 2), round(float(b[1]) / s + oy, 2), round(float(b[2]) / s + ox, 2),
            round(float(b[3]) / s + oy, 2)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpt", help="RF-DETR checkpoint (ours_s1 / both_s1)")
    ap.add_argument("--abl", required=True)
    ap.add_argument("--version", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.model == "ffdnet":
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
        yolo = YOLO(hf_hub_download(repo_id="jbarrow/FFDNet-L", filename="FFDNet-L.pt"), task="detect")
    else:
        from rfdetr import RFDETRMedium
        if a.model == "ffdetr":
            from huggingface_hub import hf_hub_download
            a.ckpt = hf_hub_download("jbarrow/FFDetr", "FFDetr.pth")
        det = RFDETRMedium(pretrain_weights=a.ckpt, num_classes=3 if a.model == "3c" else 1, resolution=1120,
                           device=a.device)
    for v in a.version:
        src = Path(a.abl) / v
        man = json.load((src / "manifest.json").open())
        dst = Path(a.out) / a.model / v
        dst.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for i in range(0, len(man), 16):
            batch = man[i:i + 16]
            if a.model == "ffdnet":
                res = yolo.predict([str(src / f"{m['pid']}.jpg") for m in batch], iou=0.1, conf=LOW, augment=True,
                                   imgsz=1600, device=0 if a.device == "cuda" else a.device, verbose=False)
                outs = [[(r.boxes.xyxy[j].tolist(), float(r.boxes.conf[j]), 0) for j in range(len(r.boxes))] for r in res]
            else:
                outs = []
                for m in batch:
                    d = det.predict(Image.open(src / f"{m['pid']}.jpg").convert("RGB"), threshold=LOW)
                    cls = d.class_id if (a.model == "3c" and d.class_id is not None) else [0] * len(d.confidence)
                    outs.append([(b, float(c), int(k)) for b, c, k in zip(d.xyxy, d.confidence, cls)])
            for m, boxes in zip(batch, outs):
                fields = [{"id": f"w{j}", "kind": KIND.get(k, "text"), "score": round(c, 4), "rect": to_points(b, m)}
                          for j, (b, c, k) in enumerate(boxes)]
                json.dump({"fields": fields, "groups": []}, (dst / f"{m['pid']}.json").open("w"))
        print(a.model, v, len(man), "pages", f"{time.time() - t0:.0f}s", flush=True)
