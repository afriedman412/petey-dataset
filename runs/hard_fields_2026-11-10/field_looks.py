"""How each key field on the 1,690 pages is drawn (style.py's own rules, run on the key's fields), plus page facts."""
import csv, json, sys
from multiprocessing import Pool
import petey_dataset as D
sys.path.insert(0, str(D.RUNS / "inventory/formats/v2"))
import style

def job(pid):
    import pymupdf
    pymupdf.TOOLS.mupdf_display_errors(False)
    k = json.load((D.KEY / f"{pid}.json").open())
    fields = k["fields"]
    boxes = [("checkbox" if f.get("kind") == "choice" else "text", f["rect"]) for f in fields]
    try:
        with pymupdf.open(D.resolve_blank(k)) as doc:
            try:
                if any(True for p in doc for _ in p.widgets()):
                    doc.bake(annots=False, widgets=True)
            except Exception:
                pass
            st = style.page_style(doc[k["page"] - 1], boxes)
    except Exception as e:
        return pid, {"error": str(e)[:100]}
    cb, tf = iter(st["cb"]), iter(st["tf"])
    look = {f["id"]: (next(cb)[0] if b[0] == "checkbox" else next(tf)[0]) for f, b in zip(fields, boxes)}
    return pid, {"look": look, "n_fields": len(fields), "chars": st["chars"]}

if __name__ == "__main__":
    pids = sorted({json.loads(l)["page"] for l in open("hard_fields.jsonl")})
    out = {}
    with Pool(6) as pool:
        for pid, r in pool.imap_unordered(job, pids, chunksize=4):
            out[pid] = r
    json.dump(out, open("field_looks.json", "w"))
    print(len(out), "pages,", sum("error" in r for r in out.values()), "errors")
