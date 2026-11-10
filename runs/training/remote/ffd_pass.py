"""FFDNet-L over the exported scraped images on the GPU box (Andrew, 2026-11-09: use FFDNet to find the fields the
publishers left out; nothing of it ships). As the benchmark ran it (petey-dataset-baselines eval/benchmark_ffd.py):
imgsz 1600, test-time augment, NMS iou 0.1, every box down to LOW with its score. One JSON line a page to
<out>/ffd_boxes.jsonl: {"pid", "boxes": [[x0, y0, x1, y1, score, cls], ...]} in pixels of the training image.
Pages already in the file are skipped on a rerun.

    python ffd_pass.py --data /data/v1 --out /data/out [--set wild] [--batch 16]
Needs: pip install ultralytics huggingface_hub
"""
import argparse, json, time
from pathlib import Path

LOW = 0.05

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="wild"); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=0)
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO
    model = YOLO(hf_hub_download(repo_id="jbarrow/FFDNet-L", filename="FFDNet-L.pt"), task="detect")
    imgs = sorted((Path(a.data) / "images" / a.set).glob("*.jpg"))
    out = Path(a.out) / "ffd_boxes.jsonl"; out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in out.open():
            done.add(json.loads(l)["pid"])
    imgs = [p for p in imgs if p.stem not in done]
    print(len(imgs), "pages to do", flush=True)
    t0 = time.time()
    with out.open("a") as f:
        for s in range(0, len(imgs), a.batch):
            batch = imgs[s:s + a.batch]
            res = model.predict([str(p) for p in batch], iou=0.1, conf=LOW, augment=True, imgsz=1600, device=a.device, verbose=False)
            for p, r in zip(batch, res):
                boxes = []
                if r.boxes is not None:
                    for b in r.boxes.cpu().numpy():
                        x0, y0, x1, y1 = (float(v) for v in b.xyxy[0])
                        boxes.append([round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1), round(float(b.conf.item()), 3), int(b.cls.item())])
                f.write(json.dumps({"pid": p.stem, "boxes": boxes}) + "\n")
            if (s // a.batch) % 50 == 0:
                el = time.time() - t0; done_n = s + len(batch)
                print(f"{done_n} pages, {el:.0f}s, {el / done_n * (len(imgs) - done_n) / 60:.0f} min left", flush=True)
    print("done", len(imgs), f"{time.time() - t0:.0f}s")
