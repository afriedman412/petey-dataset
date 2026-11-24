"""Signature pass, the check set: the scraped forms Andrew validated that sit on the val and test sides (the finder, the
manual-only detector, never trained on them), every key page of each, with the publisher's boxes from the original PDF
(its blank) and the key's printed fields as the answer (signatures; the key also marks initials printed since 11-21,
counted as they are). The same steps run on them as on the bulk pages; scoring compares what the pass would add (judged
signatures with no publisher box) with the key's printed fields that have no publisher box.

    venv/bin/python runs/training/signature_pass_2026-11-23/eval_jobs.py -> eval_jobs.jsonl
        {form, side, pdf, pages, pub: {page: [rect]}, gold: {page: [rect]}}
"""
import collections, json
from pathlib import Path

import petey_dataset as D
from petey_dataset import blueprints as B, bulk as BK, split as SP
from petey_dataset.benchmark import sides as SD

HERE = Path(__file__).parent

if __name__ == "__main__":
    ch, split, paths = SD.structure_checked(), SP.load(), B.blueprint_paths()
    forms = sorted(f for f in ch if f.split("__")[0] in ("bulk", "safe", "wild")
                   and (split.get(f) or {}).get("side") in ("val", "test"))
    n = collections.Counter()
    with (HERE / "eval_jobs.jsonl").open("w") as f:
        for form in forms:
            side = split[form]["side"]
            keys = {int(e["page_id"].rsplit("__p", 1)[1]): json.loads((D.BENCHMARK / side / f"{e['page_id']}.json").read_text())
                    for e in json.loads((D.BENCHMARK / side / "index.json").read_text()) if e["form"] == form}
            blank = B.resolve_blank(B.load(paths[form]))
            if not keys or blank is None:
                n["skipped"] += 1
                continue
            boxes, _ = BK.widget_boxes(blank)
            pages = sorted(keys)
            f.write(json.dumps({"form": form, "side": side, "pdf": str(blank), "pages": pages,
                                "pub": {pg: [b["rect"] for b in boxes if b["page"] == pg] for pg in pages},
                                "gold": {pg: [x["rect"] for x in keys[pg]["fields"] if x["kind"] == "printed"]
                                         for pg in pages}}) + "\n")
            n["forms"] += 1; n["pages"] += len(pages)
            n["printed"] += sum(1 for pg in pages for x in keys[pg]["fields"] if x["kind"] == "printed")
    print(dict(n))
