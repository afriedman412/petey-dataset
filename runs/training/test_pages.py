"""Step 6 (input) of docs/PLAN_TRAINING_RUN_2026-11-09.md: the benchmark key's pages on the val and test sides of the
split (formats/v2/split.json) as images for the remote predict step, rendered as the training images are (144 dpi,
the key's flat page PDF, runs/benchmark/key/pages). The val side is for choosing the cut-off, the test side is scored
once per model. Writes runs/training/v1/key_pages/<page id>.jpg and manifest.json [{pid, side, pt, px}].

    venv/bin/python runs/training/test_pages.py [--all]      --all: every key page (the k-fold scores train-side forms too)
"""
import json, os, sys
from pathlib import Path
import pymupdf
import petey_dataset as D

pymupdf.TOOLS.mupdf_display_errors(False)
OUT = Path(__file__).parent / os.environ.get("TRAINING_SET", "v1") / "key_pages"
SCALE = 2.0
split = json.load((D.RUNS / "inventory/formats/v2/split.json").open())["split"]
OUT.mkdir(parents=True, exist_ok=True)
man = []
for e in json.load((D.KEY / "index.json").open()):
    pid = e["page_id"]; side = split.get(pid.rsplit("__p", 1)[0])
    if side not in ("val", "test") and "--all" not in sys.argv:
        continue
    src = D.KEY / "pages" / f"{pid}.pdf"
    if not src.exists():
        print("no page pdf", pid); continue
    with pymupdf.open(str(src)) as doc:
        page = doc[0]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), colorspace=pymupdf.csRGB, alpha=False)
        (OUT / f"{pid}.jpg").write_bytes(pix.tobytes("jpeg", jpg_quality=85))
        man.append({"pid": pid, "side": side, "fields": e["fields"], "pt": [round(page.rect.width, 2), round(page.rect.height, 2)],
                    "px": [pix.width, pix.height], "origin": [round(page.rect.x0, 2), round(page.rect.y0, 2)], "scale": SCALE})
json.dump(man, (OUT / "manifest.json").open("w"))
import collections
print(len(man), "pages", collections.Counter(m["side"] for m in man), "fields", sum(m["fields"] for m in man))
