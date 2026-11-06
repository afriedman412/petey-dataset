"""The CommonForms detectors on the benchmark's pages, one arm each (2026-11-05): ffdnet_l, ffdnet_s (YOLO, the paper's
two sizes) and ffdetr (the author's later RF-DETR model). Run with the commonforms venv (torch, ultralytics, rfdetr),
not the dataset's; nothing from petey_dataset is imported, so the paths come from PETEY_DATASET or the repo root.

As the commonforms package runs them, but calling the models directly to keep each box's confidence: the page at
144 dpi (the package's render); FFDNet at imgsz 1600 with test-time augment, iou 0.1, kept from 0.3 (the package
default); FFDetr at its own size, class-agnostic NMS 0.1, kept from 0.4 (the package default). Every box down to 0.05
goes to predictions/<arm>_all (with "score", for mAP), the kept ones to predictions/<arm> for benchmark_score.
TextBox -> text, ChoiceButton -> choice, Signature -> printed. Pages already done are skipped; a line a page to
predictions/ffd_log.jsonl.

    PETEY_DATASET=<dataset> ~/.venvs/commonforms/bin/python eval/benchmark_ffd.py ffdnet_s [--limit N] [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("PETEY_DATASET") or Path(__file__).resolve().parents[1])
KEY = ROOT / "runs" / "benchmark" / "key"
OUT = ROOT / "runs" / "benchmark" / "predictions"
KIND = {0: "text", 1: "choice", 2: "printed"}
KEEP = {"ffdnet_l": 0.3, "ffdnet_s": 0.3, "ffdetr": 0.4}
LOW = 0.05


def to_fields(boxes: list[tuple[int, float, float, float, float, float]], size: tuple[float, float]) -> list[dict]:
    """(class, score, x0, y0, x1, y1 as fractions of the image) -> fields in page points, ids w0, w1, ..."""
    W, H = size
    return [{"id": f"w{i}", "kind": KIND[int(c)], "score": round(float(s), 4),        # numpy scalars to plain numbers
             "rect": [round(float(v), 2) for v in (x0 * W, y0 * H, x1 * W, y1 * H)]}
            for i, (c, s, x0, y0, x1, y1) in enumerate(boxes)]


def detector(arm: str, device: str):
    """A function: page image -> [(class, score, x0, y0, x1, y1 as fractions)]."""
    if arm in ("ffdnet_l", "ffdnet_s"):
        from commonforms.inference import FFDNetDetector
        det = FFDNetDetector("FFDNet-L" if arm == "ffdnet_l" else "FFDNet-S", device=device)

        def run(img):
            res = det.model.predict([img], iou=0.1, conf=LOW, augment=True, imgsz=1600, device=device, verbose=False)[0]
            out = []
            for b in res.boxes.cpu().numpy():
                cx, cy, w, h = (float(v) for v in b.xywhn[0])
                out.append((int(b.cls.item()), float(b.conf.item()), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
            return out
        return run
    if arm == "ffdetr":
        from commonforms.inference import FFDetrDetector
        det = FFDetrDetector("FFDetr", device=device)

        def run(img):
            d = det.model.predict(img, threshold=LOW).with_nms(threshold=0.1, class_agnostic=True)
            return [(int(c), float(s), b[0] / img.width, b[1] / img.height, b[2] / img.width, b[3] / img.height)
                    for c, s, b in zip(d.class_id, d.confidence, d.xyxy)]
        return run
    raise ValueError(arm)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("arm", choices=sorted(KEEP))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    from commonforms.inference import render_pdf
    keep, every = OUT / args.arm, OUT / f"{args.arm}_all"
    keep.mkdir(parents=True, exist_ok=True)
    every.mkdir(parents=True, exist_ok=True)
    todo = [x["page_id"] for x in json.loads((KEY / "index.json").read_text())
            if not (keep / f"{x['page_id']}.json").exists()]
    todo = todo[:args.limit] if args.limit else todo
    print(f"{args.arm}: {len(todo)} pages", flush=True)
    run = detector(args.arm, args.device)
    log = OUT / "ffd_log.jsonl"
    for pid in todo:
        t0 = time.time()
        size = json.loads((KEY / f"{pid}.json").read_text())["size"]
        fields = to_fields(run(render_pdf(str(KEY / "pages" / f"{pid}.pdf"))[0].image), size)
        (every / f"{pid}.json").write_text(json.dumps({"fields": fields, "groups": []}))
        kept = [f for f in fields if f["score"] >= KEEP[args.arm]]
        (keep / f"{pid}.json").write_text(json.dumps({"fields": kept, "groups": []}))
        with log.open("a") as f:
            f.write(json.dumps({"arm": args.arm, "page_id": pid, "seconds": round(time.time() - t0, 1),
                                "fields": len(kept), "boxes": len(fields)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
