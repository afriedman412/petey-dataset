"""Nutrient's form field detection on the benchmark's pages, as the arm nutrient (2026-11-05). Run with its own venv
(~/.venvs/nutrient, nutrient-sdk 1.0.13), in evaluation mode when NUTRIENT_LICENSE_KEY is unset; nothing from
petey_dataset is imported, so the paths come from PETEY_DATASET or the repo root.

The SDK's model alone (`Vision.detect_forms()`, offline; no AI labeling, none of the proof of concept's geometry
pass), on the page's flat PDF; boxes in pixels of the model's image, scaled by its dpi to points. As Nutrient's own
proof of concept (fabioderose-nutrient/nutrient-form-field-detection-poc): kept from 0.5 confidence. Every box goes
to predictions/nutrient_all (with "score"), the kept ones to predictions/nutrient. Text -> text, Checkbox -> choice,
Signature -> printed. Pages already done are skipped (evaluation sessions are capped at an hour: run it again);
a line a page to predictions/nutrient_log.jsonl.

    PETEY_DATASET=<dataset> ~/.venvs/nutrient/bin/python eval/benchmark_nutrient.py [--limit N]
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
KIND = {"text": "text", "checkbox": "choice", "signature": "printed"}
KEEP = 0.5


def to_fields(result: dict, origin: tuple[float, float] = (0.0, 0.0)) -> list[dict]:
    """The SDK's JSON (one page) -> fields in page points, ids n0, n1, ... (an unknown kind is text)."""
    scale = {m["pageNumber"]: (72 / m["dpiX"], 72 / m["dpiY"]) for m in result.get("metadata", [])}
    out = []
    for el in result.get("elements", []):
        sx, sy = scale.get(el["pageNumber"], (72 / 200, 72 / 200))
        for f in el.get("fields", []):
            b = f["bounds"]
            out.append({"id": f"n{len(out)}", "kind": KIND.get(str(f.get("fieldType", "")).lower(), "text"),
                        "score": round(float(f.get("confidence", 0)), 4),
                        "rect": [round(v, 2) for v in (origin[0] + b["x"] * sx, origin[1] + b["y"] * sy,
                                                      origin[0] + (b["x"] + b["width"]) * sx,
                                                      origin[1] + (b["y"] + b["height"]) * sy)]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    import nutrient_sdk as ns
    if os.environ.get("NUTRIENT_LICENSE_KEY", "").strip():
        ns.License.register_key(os.environ["NUTRIENT_LICENSE_KEY"].strip())
    keep, every = OUT / "nutrient", OUT / "nutrient_all"
    keep.mkdir(parents=True, exist_ok=True)
    every.mkdir(parents=True, exist_ok=True)
    todo = [x["page_id"] for x in json.loads((KEY / "index.json").read_text())
            if not (keep / f"{x['page_id']}.json").exists()]
    todo = todo[:args.limit] if args.limit else todo
    print(f"nutrient: {len(todo)} pages", flush=True)
    log = OUT / "nutrient_log.jsonl"
    for pid in todo:
        t0 = time.time()
        try:
            with ns.Document.open(str(KEY / "pages" / f"{pid}.pdf")) as doc:
                result = json.loads(ns.Vision.set(doc).detect_forms())
        except Exception as e:     # noqa: BLE001 - logged, the page is tried again next run
            with log.open("a") as f:
                f.write(json.dumps({"page_id": pid, "error": f"{type(e).__name__}: {e}"[:300]}) + "\n")
            print(pid, type(e).__name__, str(e)[:200], flush=True)
            continue
        fields = to_fields(result)
        (every / f"{pid}.json").write_text(json.dumps({"fields": fields, "groups": []}))
        kept = [f for f in fields if f["score"] >= KEEP]
        (keep / f"{pid}.json").write_text(json.dumps({"fields": kept, "groups": []}))
        with log.open("a") as f:
            f.write(json.dumps({"page_id": pid, "seconds": round(time.time() - t0, 1), "fields": len(kept),
                                "boxes": len(fields)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
