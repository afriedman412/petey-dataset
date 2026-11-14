"""The CommonForms test pages (runs/benchmark/cf_key, 1,000 English pages) as images for remote/predict.py, rendered as
the key pages are (test_pages.py: 2x, JPEG 85): plan PLAN_LOCAL_STAGES_2026-11-13.md C1, the outside benchmark.
Writes runs/training/cf_eval/key_pages/<page id>.jpg + manifest.json [{pid, side: "cf", pt, px, scale, origin}]."""
import json
from pathlib import Path
import pymupdf
import petey_dataset as D
pymupdf.TOOLS.mupdf_display_errors(False)
CF = D.BENCHMARK / "cf_key"
OUT = Path(__file__).parent / "key_pages"
OUT.mkdir(parents=True, exist_ok=True)
man = []
for e in json.load((CF / "index.json").open()):
    pid = e["page_id"]
    page = pymupdf.open(str(CF / "pages" / f"{pid}.pdf"))[0]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0))
    (OUT / f"{pid}.jpg").write_bytes(pix.tobytes("jpeg", jpg_quality=85))
    man.append({"pid": pid, "side": "cf", "pt": [page.rect.width, page.rect.height], "px": [pix.width, pix.height],
                "scale": 2.0, "origin": [page.rect.x0, page.rect.y0]})
json.dump(man, (OUT / "manifest.json").open("w"))
print(len(man), "pages")
