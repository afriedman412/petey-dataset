"""The bulk (scraped) half of the dataset build (petey/docs/PLAN_DATASET_BUILD_2026-11-22.md; Andrew, 2026-11-23: "all
the dataset pieces should live in the petey-dataset repo (not the petey repo)"). Labels are the publishers' boxes
(`widget_boxes`, moved here from petey's acquisition/safedocs_stage.py, which now imports it), improved by the
recorded passes, never rerun at build time:

- the bulk screen's pages (runs/training/screen/decide.json): kept pages, and kept negatives (pages with no
  publisher box, kept as empty pages for training);
- forms left out: every scraped form with a structure check (it is a manual form now, on its own side), ignored
  forms (by the id after the section prefix), and the forms whose publisher has a val or test form
  (runs/benchmark/bulk_excluded.json, written by every key update);
- boxes: stacked duplicates and text slivers out (under SLIVER pt on the smaller side and SLIVER_ASPECT times as long);
  text boxes the signature pass called hand-written typed printed (registry/recorded/signatures_bulk.json, PDF points);
- signature fields the publishers drew no box for added as printed fields (registry/recorded/signatures_bulk_added.json,
  the 2026-11-23 signature pass: 7,520 on 4,855 pages), unless a publisher box is already on the spot;

No painting (Andrew, 2026-11-23: "ambiguity in the training data is normal, painting is adding to the problem"): the
page is rendered as the PDF shows it, fields the publisher left unboxed included. Builds before then painted
FFDNet-L's boxes with no publisher box under them white (runs/training/v1/ffd_ignore.json, kept as history).
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Optional

import petey_dataset as D

AREAS = {"wild_gov": "wg_", "wild_private": "wp_"}
STACKED = 0.8                  # IoU at which two widgets of a kind on one page are one printed box
SLIVER, SLIVER_ASPECT = 4, 3   # pt: a text box thinner than SLIVER and SLIVER_ASPECT times as long is no field
SIG_TOL = 0.6                  # pt: a recorded signature box and a publisher box this close on every edge are one
SCREEN = D.RUNS / "training" / "screen" / "decide.json"
EXCLUDED = D.BENCHMARK / "bulk_excluded.json"
SIGNATURES = D.ROOT / "registry" / "recorded" / "signatures_bulk.json"
SIGNATURES_ADDED = D.ROOT / "registry" / "recorded" / "signatures_bulk_added.json"
ADD_COVER = 0.5                # a recorded added box this much on a publisher box (either way) is that box, not added


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def widget_boxes(pdf: Path, dropped: Optional[list] = None) -> tuple[list[dict], list[set[str]]]:
    """(boxes {id, page, rect, kind, name}, the publisher's groups as sets of stub names f<id>, one page each), ids in
    reading order. Push buttons are no fields; a widget stacked on an earlier one of its kind (2026-10-27: 13 of 427
    benchmark forms, one printed box) is left out and, when `dropped` is given, appended to it."""
    import pymupdf
    skip = (pymupdf.PDF_WIDGET_TYPE_BUTTON,)
    choice = (pymupdf.PDF_WIDGET_TYPE_CHECKBOX, pymupdf.PDF_WIDGET_TYPE_RADIOBUTTON)
    rows = []
    doc = pymupdf.open(str(pdf))
    try:
        for pno, page in enumerate(doc, start=1):
            for w in page.widgets() or []:
                if w.field_type in skip:
                    continue
                r = [round(c, 2) for c in w.rect]
                if r[2] - r[0] < 1 or r[3] - r[1] < 1:
                    continue
                kind = ("radio" if w.field_type == pymupdf.PDF_WIDGET_TYPE_RADIOBUTTON else "checkbox") \
                    if w.field_type in choice else "text"
                rows.append({"page": pno, "rect": r, "kind": kind, "name": w.field_name or ""})
    finally:
        doc.close()
    rows.sort(key=lambda b: (b["page"], round(b["rect"][1] / 4), b["rect"][0]))
    kept: list[dict] = []
    for b in rows:
        on = next((k for k in kept if k["page"] == b["page"] and k["kind"] == b["kind"]
                   and iou(k["rect"], b["rect"]) >= STACKED), None)
        if on is None:
            kept.append(b)
        elif dropped is not None:
            dropped.append({"page": b["page"], "rect": b["rect"], "kind": b["kind"], "widget_name": b["name"],
                            "reason": f"stacked on widget {on['name']!r}: one printed box"})
    rows = kept
    # a publisher's group stays on its page (2026-10-31: ATF Form 4 names each box the same on all three copies)
    by_name: dict[tuple[str, int], set[str]] = collections.defaultdict(set)
    for i, b in enumerate(rows, start=1):
        b["id"] = str(i)
        if b["kind"] != "text" and b["name"]:
            by_name[(b["name"], b["page"])].add(f"f{i}")
    return rows, [g for g in by_name.values() if len(g) > 1]


def sliver(r) -> bool:
    """A text box too thin to be a field."""
    w, h = r[2] - r[0], r[3] - r[1]
    return min(w, h) < SLIVER and max(w, h) > SLIVER_ASPECT * max(min(w, h), 0.1)


def form_id(area: str, uid: str) -> str:
    return f"wild__{AREAS[area]}{uid}"


def pages(manual: set[str], ignored: set[str], excluded: set[str], screen: Optional[dict] = None,
          forms: Optional[dict] = None) -> tuple[list[dict], collections.Counter]:
    """The bulk pages to build: [{form, area, uid, page, negative, file, sector, site}], and what was left out.
    `manual`, `ignored`, `excluded`: form ids, compared after the section prefix (wg_<uid> / wp_<uid>), so a scraped
    form validated as bulk__wg_x or safe__wp_y leaves wild__wg_x / wild__wp_y."""
    from petey_dataset import pdfs as P
    screen = screen if screen is not None else json.loads(SCREEN.read_text())
    forms = forms if forms is not None else {a: P.load(a)["forms"] for a in AREAS}
    tail = lambda ids: {i.split("__", 1)[-1] for i in ids}
    man, ign, exc = tail(manual), tail(ignored), tail(excluded)
    out, left = [], collections.Counter()
    for neg, key in ((False, "kept"), (True, "negatives")):
        for area, uid, pg in screen[key]:
            t = f"{AREAS[area]}{uid}"
            why = ("manual (structure-checked)" if t in man else "ignored form" if t in ign
                   else "publisher on val or test" if t in exc else None)
            f = forms[area].get(uid)
            if why is None and f is None:
                why = "no PDF in the checksum list"
            if why:
                left[why] += 1
                continue
            out.append({"form": form_id(area, uid), "area": area, "uid": uid, "page": int(pg), "negative": neg,
                        "file": f["file"], "sector": f.get("sector"), "site": f.get("site")})
    return out, left


def signature_boxes(rec: Optional[dict] = None) -> dict[str, list]:
    rec = rec if rec is not None else json.loads(SIGNATURES.read_text())
    return rec["pages"]


def added_signatures(rec: Optional[dict] = None) -> dict[str, list]:
    """{page id: [rect in PDF points]}: signature fields the publishers drew no box for, added as printed fields (the
    2026-11-23 signature pass; Andrew looked the sample over 2026-11-24: "looks pretty good")."""
    rec = rec if rec is not None else json.loads(SIGNATURES_ADDED.read_text())
    return rec["pages"]


def _bake(doc) -> None:
    """Widget appearances into the page, the widgets and annotations gone (the benchmark's flat page)."""
    if any(True for p in doc for _ in p.widgets()) or any(True for p in doc for _ in p.annots()):
        doc.bake(annots=False, widgets=True)
        for p in doc:
            for w in list(p.widgets()):
                p.delete_widget(w)
            for a in list(p.annots()):
                p.delete_annot(a)


def build_form(job: tuple) -> tuple[list[dict], Optional[str]]:
    """One scraped form -> its rows. job = (form id, pdf path, [(page, negative)], {page id: signature pt}, images
    folder, scale, jpeg quality, meta[, {page id: added signature pt}]). Each page: publisher boxes (slivers out,
    signatures typed), the recorded added signatures as printed fields (unless a publisher box is already there), the
    page rendered as the PDF shows it and saved once."""
    form, pdf, pgs, sigs, images, scale, q, meta, *rest = job
    adds = rest[0] if rest else {}
    try:
        import pymupdf
        pymupdf.TOOLS.mupdf_display_errors(False)
        boxes, _ = widget_boxes(Path(pdf))
        by_page = collections.defaultdict(list)
        slivers = 0
        for b in boxes:
            if b["kind"] == "text" and sliver(b["rect"]):
                slivers += 1
                continue
            by_page[b["page"]].append(b)
        rows = []
        with pymupdf.open(str(pdf)) as doc:
            _bake(doc)
            for pg, neg in pgs:
                pid = f"{form}__p{pg}"
                page = doc[pg - 1]
                x0, y0 = page.rect.x0, page.rect.y0
                pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
                (Path(images) / f"{pid}.jpg").write_bytes(pix.tobytes("jpeg", jpg_quality=q))
                sig = sigs.get(pid, [])
                px = lambda r: [round((r[0] - x0) * scale, 1), round((r[1] - y0) * scale, 1),
                                round((r[2] - x0) * scale, 1), round((r[3] - y0) * scale, 1)]
                lab = []
                for b in by_page.get(pg, []):
                    k = b["kind"]
                    if k == "text" and any(all(abs(u - v) <= SIG_TOL for u, v in zip(b["rect"], s)) for s in sig):
                        k = "printed"
                    lab.append([px(b["rect"]), k])
                pub = [b["rect"] for b in by_page.get(pg, [])]
                for r in adds.get(pid, []):
                    area = lambda a: max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
                    on = lambda p: max(0.0, min(r[2], p[2]) - max(r[0], p[0])) * max(0.0, min(r[3], p[3]) - max(r[1], p[1]))
                    if not any(on(p) >= ADD_COVER * area(r) or on(p) >= ADD_COVER * area(p) for p in pub):
                        lab.append([px(r), "printed"])
                rows.append({"pid": pid, "form": form, "page": pg, "side": "train", "set": "bulk",
                             "negative": not lab, "train_negative": bool(neg), **meta,
                             "pt": [round(page.rect.width, 2), round(page.rect.height, 2)], "px": [pix.width, pix.height],
                             "origin": [round(x0, 2), round(y0, 2)], "scale": scale, "boxes": lab,
                             "img": f"images/{pid}.jpg"})
        return rows, None
    except Exception as e:  # noqa: BLE001  (one bad form must not stop the build; reported)
        return [], f"{form}: {type(e).__name__}: {e}"
