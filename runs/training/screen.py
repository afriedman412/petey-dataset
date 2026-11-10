"""Step 1 of docs/PLAN_TRAINING_RUN_2026-11-09.md (petey repo): per-page facts for every scraped form (petey-dataset
runs/acquisition/wild_gov, wild_private), from which decide.py screens the training set. Nothing is dropped here.

Per form: the publisher's boxes (the stager's widget_boxes: stacked duplicates gone, push buttons aside), then the
form flattened as the benchmark flattens pages (appearances baked in, widgets gone). Per page:

    n_pub / n_text / n_choice   publisher boxes on the page (text includes signature widgets)
    n_sliver                    of them, boxes under SLIVER pt wide or tall (the junk review: 124 two-point boxes)
    n_cand / n_cov              printed answer places from the finder's fast vector readers (step2flat lattice cells +
                                finder_addons write-on lines, 30 pt or wider) and how many a publisher box covers
                                (overlap 0.3 or the same line)
    n_cand_empty / n_cov_empty  the same for places with no printed word in them (a cell with a caption printed in it
                                is a label, not a place to write): low coverage = a near-empty page
    n_on_text                   text boxes with the original page's printed words running through them (0.3 of the
                                width; many publishers print the caption inside the box, so a stat, not a test)
    n_words, vocab, dhash       the inventory's page fingerprint (formats/v2/meta.py: [a-z0-9]+ words, 16x16 dhash)
    stop_share                  share of words that are common English words (non-English forms)
    rot, vert_share             the page's /Rotate and the share of text lines not running left to right
    signs                       the page mentions signing (the signature pass applies)

One JSON line a form to runs/training/screen/pages.jsonl; a rerun skips forms already there. Staged forms (the review
sample) go first. Run from the petey repo:

    PYTHONPATH=.:acquisition venv/bin/python <petey-dataset>/runs/training/screen.py [--workers 6] [--limit N]
"""
import argparse, collections, json, re, sys, time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, "acquisition")
import pymupdf
import petey_dataset as D

pymupdf.TOOLS.mupdf_display_errors(False)
ACQ = D.RUNS / "acquisition"
OUT = D.RUNS / "training" / "screen"
WORD = re.compile(r"[a-z0-9]+")
SIGNS = re.compile(r"\b(sign|signs|signed|signature|signatures|signer|initials?)\b", re.I)
STOP = set("the of and to in a for or is on by be this that with as are at from your if not any all you an it will "
           "has have been may must please date name address city state zip phone number form section signature yes no "
           "other than each type information required following under use only".split())
MIN_W = 30
SLIVER = 4


def overlap(a, b):
    """Share of the smaller box inside the other (sig_rule.overlap)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    sa = (a[2] - a[0]) * (a[3] - a[1]); sb = (b[2] - b[0]) * (b[3] - b[1])
    m = min(sa, sb)
    return ix * iy / m if m > 0 else 0


def same_line(a, b):
    """The two boxes share a row and overlap sideways (sig_rule.same_line)."""
    ya, yb = (a[1] + a[3]) / 2, (b[1] + b[3]) / 2
    return abs(ya - yb) <= 6 and min(a[2], b[2]) - max(a[0], b[0]) > 0


def facts(job):
    src, rec = job
    pdf = ACQ / src / "pdf" / rec["sector"] / rec["file_name"]
    out = {"src": src, "url_id": rec["url_id"], "sector": rec["sector"], "site": rec.get("domain") or rec.get("host"),
           "file": str(pdf.relative_to(ACQ)), "pages": []}
    try:
        import safedocs_stage as ST
        from step2flat import lattice
        from petey.synth import finder_addons as FA
        from eval.page_inventory import dhash
        boxes, _ = ST.widget_boxes(pdf, [])
        pub = collections.defaultdict(list)
        for b in boxes:
            pub[b["page"]].append(b)
        out["pub"] = [[b["page"], b["rect"], b["kind"]] for b in boxes]
        doc = pymupdf.open(str(pdf))
        orig_words = [page.get_text("words") for page in doc]
        if any(True for p in doc for _ in p.widgets()) or any(True for p in doc for _ in p.annots()):
            doc.bake(annots=False, widgets=True)
            for p in doc:
                for w in list(p.widgets()):
                    p.delete_widget(w)
                for a in list(p.annots()):
                    p.delete_annot(a)
        cells = lattice.lattice_fields(doc)
        for pno, page in enumerate(doc, start=1):
            text = page.get_text()
            words = WORD.findall(text.lower())
            lines = [ln for bl in page.get_text("dict")["blocks"] for ln in bl.get("lines", [])]
            vert = sum(1 for ln in lines if abs(ln["dir"][0]) < 0.5)
            wds = orig_words[pno - 1]

            def text_through(r):
                x0, y0, x1, y1 = r
                inside = [w for w in wds if w[0] >= x0 - 1 and w[2] <= x1 + 1 and y0 < (w[1] + w[3]) / 2 < y1]
                return sum(w[2] - w[0] for w in inside) > 0.3 * (x1 - x0)
            cands = [c["rect"] for c in cells if int(c.get("page", 0)) == pno - 1 and c.get("kind") == "text"]
            cands += [[r.x0, r.y0, r.x1, r.y1] for r in FA.underline_rects(page)]
            cands = [c for c in cands if c[2] - c[0] >= MIN_W]
            have = [b["rect"] for b in pub[pno]]
            covered = lambda c: any(overlap(c, h) >= 0.3 or same_line(c, h) for h in have)
            cov = sum(1 for c in cands if covered(c))
            empty = [c for c in cands if not any(c[0] <= (w[0] + w[2]) / 2 <= c[2] and c[1] <= (w[1] + w[3]) / 2 <= c[3] for w in wds)]
            cov_empty = sum(1 for c in empty if covered(c))
            on_text = sum(1 for b in pub[pno] if b["kind"] == "text" and text_through(b["rect"]))
            sliver = sum(1 for b in pub[pno] if b["rect"][2] - b["rect"][0] < SLIVER or b["rect"][3] - b["rect"][1] < SLIVER)
            out["pages"].append({
                "page": pno, "w": round(page.rect.width), "h": round(page.rect.height), "rot": page.rotation,
                "n_words": len(words), "vocab": sorted(set(words)), "dhash": dhash(page),
                "stop_share": round(sum(1 for w in words if w in STOP) / len(words), 3) if words else None,
                "vert_share": round(vert / len(lines), 3) if lines else None,
                "n_pub": len(pub[pno]), "n_text": sum(1 for b in pub[pno] if b["kind"] == "text"),
                "n_choice": sum(1 for b in pub[pno] if b["kind"] != "text"),
                "n_sliver": sliver, "n_cand": len(cands), "n_cov": cov, "n_cand_empty": len(empty), "n_cov_empty": cov_empty,
                "n_on_text": on_text, "signs": bool(SIGNS.search(text))})
        doc.close()
    except Exception as e:  # noqa
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def jobs(limit=None):
    staged = {json.loads(l)["url_id"] for l in (ACQ / "wild_staged.jsonl").open()}
    done = set()
    if (OUT / "pages.jsonl").exists():
        for l in (OUT / "pages.jsonl").open():
            try:
                done.add(json.loads(l)["url_id"])
            except Exception:
                pass
    out = []
    for src in ("wild_gov", "wild_private"):
        for l in (ACQ / src / "fetched.jsonl").open():
            r = json.loads(l)
            if r.get("kept") and r["url_id"] not in done:
                out.append((src, r))
    out.sort(key=lambda j: j[1]["url_id"] not in staged)
    return out[:limit] if limit else out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    js = jobs(a.limit)
    print(len(js), "forms to do", flush=True)
    t0 = time.time(); n = 0; npg = 0; err = 0
    with (OUT / "pages.jsonl").open("a") as f, Pool(a.workers) as pool:
        for r in pool.imap_unordered(facts, js, chunksize=4):
            f.write(json.dumps(r) + "\n"); f.flush()
            n += 1; npg += len(r.get("pages", [])); err += "error" in r
            if n % 200 == 0:
                el = time.time() - t0
                print(f"{n} forms, {npg} pages, {err} errors, {el:.0f}s, {el / n * (len(js) - n) / 60:.0f} min left", flush=True)
    print(f"done: {n} forms, {npg} pages, {err} errors, {time.time() - t0:.0f}s")
