"""Signature pass on the bulk pages, step 1 (Andrew, 2026-11-23: add the signature fields publishers drew no box for;
finder = the manual-only detector of build f3b20fb1, seed 1: gold labels alone; no FFDNet boxes; run locally): the
pages to look at, exactly the build's bulk pages (petey_dataset.bulk.pages, the inputs of build 89386fa0 unchanged),
with each page's publisher boxes (all of them, slivers too: a candidate under any publisher box is not missing).

    venv/bin/python runs/training/signature_pass_2026-11-23/jobs.py   -> jobs.jsonl {form, pdf, pages, pub: {page: [rect]}}
"""
import collections, json
from pathlib import Path

from petey_dataset import bulk as BK, ignored_forms, pdfs as P
from petey_dataset.benchmark import sides as SD

HERE = Path(__file__).parent

if __name__ == "__main__":
    todo, left = BK.pages(set(SD.structure_checked()), set(ignored_forms.load()),
                          set(json.loads(BK.EXCLUDED.read_text())["forms"]))
    per = collections.defaultdict(list)
    for p in todo:
        per[p["form"]].append(p)
    n = 0
    with (HERE / "jobs.jsonl").open("w") as f:
        for form, ps in sorted(per.items()):
            pdf = P.AREAS[ps[0]["area"]][0] / ps[0]["file"]
            boxes, _ = BK.widget_boxes(pdf)
            pages = sorted(p["page"] for p in ps)
            pub = {pg: [b["rect"] for b in boxes if b["page"] == pg] for pg in pages}
            f.write(json.dumps({"form": form, "pdf": str(pdf), "pages": pages, "pub": pub}) + "\n")
            n += len(pages)
    print(len(per), "forms,", n, "pages; left out:", dict(left))
