"""Steps 2 and 3 of docs/PLAN_TRAINING_RUN_2026-11-09.md (petey repo): the training images and labels.

Two sets, one row a page in runs/training/v1/labels/<set>.jsonl, images in runs/training/v1/images/<set>/<pid>.jpg:

    wild    the scraped pages decide.py kept (runs/training/screen/decide.json): the page flattened as the benchmark
            flattens pages (widget appearances baked in, widgets gone), labels = the publisher's boxes (the stager's
            widget_boxes: stacked duplicates gone; text slivers left out: under SLIVER pt on the smaller side and
            more than SLIVER_ASPECT times as long, the 124 two-point boxes of the junk review; small checkboxes stay,
            Andrew 2026-11-09: "there are lots of small checkboxes"), one class but the kind kept beside. Scraped forms Andrew validated (sections wild / safe) are left to the ours set.
    ours    every page with fields of a validated form on the train or val side of the split (formats/v2/split.json;
            validated scraped forms not in the split count as train, their publishers were scraped as train),
            labels = the blueprint's boxes (petey_dataset.benchmark.key.page_keys), every one of them: the fields the
            key ignores (unruled stacks) are labels here (Andrew, 2026-11-09: that exclusion was for programmatic
            signals, "we are training a model, there's no reason to exclude them now"). Pages ignored on the review
            page left out. The test side is not exported.

Ignore areas (decision 2: painted white so the model never learns an unlabelled field as background) are NOT made
here any more. Two attempts failed Andrew's spot check (2026-11-09): the signature pass + bands around signing labels
painted beside the line instead of on it; the fast vector readers' empty places missed typed-underscore lines and
painted slivers along table rules. The pass that works is FFDNet-L over the exported images on the GPU box
(remote/ffd_pass.py, remote/paint.py): its boxes with no publisher box under them are painted on the JPEGs there and
written back into the labels as ignore areas tagged "ffd". This export writes the images unpainted, "ignore": [].
Pages with no fields: 1 in NEG_KEEP kept as negatives (decision 8; decide.py picks the wild ones).

Row: {pid, set, side, form, src, site, sector, page, pt: [w, h], px: [W, H], scale, origin: [x0, y0],
      boxes: [[x0, y0, x1, y1], kind], ignore: [[x0, y0, x1, y1], why], img}   pixel coordinates, top left origin.
A rerun skips pages already in the labels file (by page, so a changed decide.json adds its new pages). Run from the petey repo:

    PYTHONPATH=.:acquisition venv/bin/python <petey-dataset>/runs/training/export.py [wild|ours] [--workers 6]
        [--limit N] [--probe]        --probe: no decide.json yet, take the first N screened forms whole
"""
import argparse, collections, json, os, random, sys, time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, "acquisition")
import petey_dataset as D

SP = Path(__file__).parent
WR = D.RUNS / "inventory" / "wild_review"
INV = D.RUNS / "inventory" / "formats" / "v2"
ACQ = D.RUNS / "acquisition"
OUT = D.RUNS / "training" / os.environ.get("TRAINING_SET", "v1")   # v2 (2026-11-12): the bulk forms + the cleaned labels
DPI = 144
SCALE = DPI / 72
JPEG_Q = 85
SLIVER = 4
SLIVER_ASPECT = 3
NEG_KEEP = 4
SEED = 11


def _mods():
    """The heavy imports, once a process."""
    if "SS" in globals():
        return
    global pymupdf, ST, K
    import pymupdf
    pymupdf.TOOLS.mupdf_display_errors(False)
    import safedocs_stage as ST
    from petey_dataset.benchmark import key as K


def _bake(doc):
    if any(True for p in doc for _ in p.widgets()) or any(True for p in doc for _ in p.annots()):
        doc.bake(annots=False, widgets=True)
        for p in doc:
            for w in list(p.widgets()):
                p.delete_widget(w)
            for a in list(p.annots()):
                p.delete_annot(a)


def _render(page, ignore, dst):
    """Paint the ignore areas white, render, write the JPEG. Returns (px size, origin)."""
    for r, _ in ignore:
        page.draw_rect(pymupdf.Rect(r), color=(1, 1, 1), fill=(1, 1, 1), width=0)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), colorspace=pymupdf.csRGB, alpha=False)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(pix.tobytes("jpeg", jpg_quality=JPEG_Q))
    return [pix.width, pix.height], [page.rect.x0, page.rect.y0]


def _px(r, origin):
    return [round((r[0] - origin[0]) * SCALE, 1), round((r[1] - origin[1]) * SCALE, 1),
            round((r[2] - origin[0]) * SCALE, 1), round((r[3] - origin[1]) * SCALE, 1)]


def sliver(r):
    """A text box too thin to be a field: smaller side under SLIVER pt, more than SLIVER_ASPECT times as long."""
    w, h = r[2] - r[0], r[3] - r[1]
    return min(w, h) < SLIVER and max(w, h) > SLIVER_ASPECT * max(min(w, h), 0.1)


def export_form(job):
    """One form -> rows. job = (set, meta, pages to do [(page, negative?)], pdf path, labels by page or None)."""
    _mods()
    which, meta, pages, pdf, labels = job
    rows, err = [], None
    try:
        doc = pymupdf.open(str(pdf))
        if which == "wild":
            boxes, _ = ST.widget_boxes(pdf, [])
            labels = collections.defaultdict(list)
            slivers = 0
            for b in boxes:
                r = b["rect"]
                if b["kind"] == "text" and sliver(r):
                    slivers += 1; continue
                labels[b["page"]].append((r, b["kind"]))
            meta = dict(meta, slivers=slivers)
        _bake(doc)
        for pg, neg in pages:
            page = doc[pg - 1]
            ignore = []
            pid = f"{meta['form']}__p{pg}"
            img = OUT / "images" / which / f"{pid}.jpg"
            px, origin = _render(page, ignore, img)
            rows.append({"pid": pid, "set": which, **meta, "page": pg, "negative": neg,
                         "pt": [round(page.rect.width, 1), round(page.rect.height, 1)], "px": px, "scale": SCALE,
                         "origin": [round(v, 2) for v in origin],
                         "boxes": [[_px(r, origin), k] for r, k in labels.get(pg, [])],
                         "ignore": [[_px(r, origin), why] for r, why in ignore],
                         "img": str(img.relative_to(OUT))})
        doc.close()
    except Exception as e:  # noqa
        err = f"{meta['form']}: {type(e).__name__}: {e}"
    return rows, err


def wild_jobs(limit, probe):
    fetched = {}
    for src in ("wild_gov", "wild_private"):
        for l in (ACQ / src / "fetched.jsonl").open():
            r = json.loads(l)
            if r.get("kept"):
                fetched[(src, r["url_id"])] = r
    validated = {b.split("__", 1)[1][3:] for b in validated_forms() if b.startswith(("wild__", "safe__"))}
    pages = collections.defaultdict(list)
    if probe:
        for l in (D.RUNS / "training" / "screen" / "pages.jsonl").open():
            r = json.loads(l)
            if "error" in r or r["url_id"] in validated:
                continue
            for p in r["pages"]:
                pages[(r["src"], r["url_id"])].append((p["page"], p["n_pub"] == 0))
            if limit and len(pages) >= limit:
                break
    else:
        dec = json.load((D.RUNS / "training" / "screen" / "decide.json").open())
        for src, uid, pg in dec["kept"]:
            pages[(src, uid)].append((pg, False))
        for src, uid, pg in dec["negatives"]:
            pages[(src, uid)].append((pg, True))
    out = []
    for (src, uid), pgs in pages.items():
        if uid in validated:
            continue
        f = fetched[(src, uid)]
        stem = ("wg_" if src == "wild_gov" else "wp_") + uid
        meta = {"side": "train", "form": f"wild__{stem}", "src": src, "site": f.get("domain") or f.get("host"),
                "sector": f["sector"]}
        out.append(("wild", meta, sorted(pgs), ACQ / src / "pdf" / f["sector"] / f["file_name"], None))
    return out[:limit] if (limit and not probe) else out


def validated_forms():
    """Review ids of every form Andrew validated (the signature pass's rule: structure stamp, or every field checked)."""
    if hasattr(validated_forms, "ids"):
        return validated_forms.ids
    paths = D.blueprint_paths(); ids = {}
    for bid, p in paths.items():
        if bid.split("__", 1)[0] == "old":
            continue
        try:
            v = D.load_verdicts(bid); bp = D.load(p)
            ck = D.checked(v, p, bp)
            if D.structure(v, p) or (ck and ck.get("validated")):
                ids[bid] = p
        except Exception:
            continue
    validated_forms.ids = ids
    return ids


def ours_jobs(limit, test_side=False):
    from petey_dataset import ignored_forms, ignored_pages
    _mods()
    split = json.load((INV / "split.json").open())["split"]
    ign_p, ign_f = ignored_pages.load(), ignored_forms.load()
    rng = random.Random(SEED)
    out, skipped = [], collections.Counter()
    for bid, p in sorted(validated_forms().items()):
        if bid in ign_f:                          # ignored is ignored, stays out of everything (Andrew, 2026-11-21)
            skipped["ignored forms"] += 1
            continue
        side = split.get(bid) or ("train" if bid.startswith(("wild__", "safe__", "bulk__")) else None)
        if side not in ("train", "val") and not (test_side and side == "test"):
            skipped["test side" if side == "test" else "not in the split"] += 1
            continue
        bp = D.load(p)
        blank = D.resolve_blank(bp)
        if not blank:
            skipped["no blank"] += 1
            continue
        keys = K.page_keys(bp)
        import pymupdf
        try:
            n_pages = len(pymupdf.open(str(blank)))
        except Exception:
            skipped["unreadable blank"] += 1
            continue
        labels, pages = {}, []
        for pg in range(1, n_pages + 1):
            pid = f"{bid}__p{pg}"
            if pid in ign_p:
                skipped["ignored pages"] += 1
                continue
            fs = keys.get(pg, {}).get("fields", [])
            if not fs:
                if rng.randrange(NEG_KEEP) == 0:
                    pages.append((pg, True))
                continue
            labels[pg] = [(f["rect"], f["kind"]) for f in fs]
            pages.append((pg, False))
        if pages:
            meta = {"side": side, "form": bid, "src": bid.split("__", 1)[0], "site": None, "sector": None}
            out.append(("ours", meta, pages, blank, labels))
    print("ours: forms skipped", dict(skipped), flush=True)
    return out[:limit] if limit else out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["wild", "ours"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--forms", nargs="*", help="wild: only these url ids")
    ap.add_argument("--test-side", action="store_true", help="ours: the test side too (for the k-fold, 2026-11-10; never for an arm)")
    a = ap.parse_args()
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    lab = OUT / "labels" / f"{a.which}.jsonl"
    done = set()
    if lab.exists():
        for l in lab.open():
            try:
                done.add(json.loads(l)["pid"])
            except Exception:
                pass
    jobs = []
    for j in (wild_jobs(a.limit, a.probe) if a.which == "wild" else ours_jobs(a.limit, a.test_side)):
        if a.forms and j[1]["form"].split("__", 1)[1][3:] not in a.forms:
            continue
        pages = [(pg, neg) for pg, neg in j[2] if f"{j[1]['form']}__p{pg}" not in done]
        if pages:
            jobs.append((j[0], j[1], pages, j[3], j[4]))
    print(len(jobs), "forms to export,", sum(len(j[2]) for j in jobs), "pages", flush=True)
    t0 = time.time(); n = npg = nerr = 0
    with lab.open("a") as f, (OUT / "errors.log").open("a") as ef, Pool(a.workers) as pool:
        for rows, err in pool.imap_unordered(export_form, jobs, chunksize=2):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush(); n += 1; npg += len(rows)
            if err:
                nerr += 1; ef.write(err + "\n"); ef.flush()
            if n % 100 == 0:
                el = time.time() - t0
                print(f"{n} forms, {npg} pages, {nerr} errors, {el:.0f}s, {el / n * (len(jobs) - n) / 60:.0f} min left", flush=True)
    print(f"done: {n} forms, {npg} pages, {nerr} errors, {time.time() - t0:.0f}s")
