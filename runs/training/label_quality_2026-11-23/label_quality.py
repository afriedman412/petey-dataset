"""The publishers' own boxes against the saved blueprints, repeated 2026-11-23 (Andrew: "can we repeat the publisher
widget research? and, are you able to see how much I had to manually correct the fields in the manual forms?").

The 2026-11-12 run (bulk_screen_2026-11-12/label_quality.py) read the publisher boxes from the 11-09 training export,
so it saw only the 156 bulk forms in it. This one reads them straight from each form's PDF (bulk.widget_boxes: push
buttons, specks and stacked duplicates out) for every structure-checked form whose blank has widgets, on every page,
and splits the forms into bulk (scraped, `bulk__`) and manual (every other section). Matched one to one at IoU >= 0.5,
as before. A matched pair is "as published" at IoU >= 0.9, else "moved / resized"; a second pass pairs what is left
at IoU >= 0.2 or centre inside ("reshaped"). Pages with no saved field are left out (extra copies). Flat blanks (no widgets) have no
publisher boxes to compare and are only counted.

    venv/bin/python runs/training/label_quality_2026-11-23/label_quality.py   -> label_quality.txt, per_form.csv
"""
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from petey_dataset.blueprints import blueprint_paths, working_path, load, widgets, is_printed, resolve_blank
from petey_dataset.bulk import widget_boxes, iou
from petey_dataset import verdicts as V
from petey_dataset import pdfs as PD

HERE = Path(__file__).parent
MATCH, SAME, RESHAPE = 0.5, 0.9, 0.2


def inside(r, q, pad=1.0):
    """r's centre inside q."""
    cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
    return q[0] - pad <= cx <= q[2] + pad and q[1] - pad <= cy <= q[3] + pad


def match(pub, real):
    """{publisher index: (real index, iou)}, greedy by IoU."""
    pairs = sorted(((iou(p, r), i, j) for i, p in enumerate(pub) for j, r in enumerate(real)), reverse=True)
    used_p, used_r, out = set(), set(), {}
    for v, i, j in pairs:
        if v < MATCH:
            break
        if i not in used_p and j not in used_r:
            used_p.add(i); used_r.add(j); out[i] = (j, v)
    return out


_SCRAPED = {}


def original(b, bp):
    """A scraped form's PDF as downloaded (its source_pdfs copy had the widgets taken off): wild by the id after the
    section prefix (wg_<uid> / wp_<uid>); the municipal, publisher and SafeDocs scrapes at
    runs/acquisition/<scrape>/pdf/<tier>/<file>, from source_pdf <scrape>_<tier>/<uid>.pdf (SafeDocs files go by the
    corpus file name)."""
    uid = b.split("__", 1)[1]
    area = {"wg_": "wild_gov", "wp_": "wild_private"}.get(uid[:3])
    if area is None:
        src = Path(str(bp.get("source_pdf") or ""))
        scrape, _, tier = src.parent.name.partition("_")
        if scrape not in ("municipal", "publishers", "safedocs") or not tier:
            return None
        name = (bp.get("x_petey_source") or {}).get("file_name") or src.name
        p = PD.ACQ / scrape / "pdf" / tier / name
        return p if p.is_file() else None
    if area not in _SCRAPED:
        _SCRAPED[area] = PD.load(area)["forms"]
    f = _SCRAPED[area].get(uid[3:])
    p = PD.AREAS[area][0] / f["file"] if f else None
    return p if p and p.is_file() else None


def one(b):
    P = blueprint_paths()
    p = working_path(b, P)
    if p is None:
        return None
    bp = load(p)
    if not V.structure_ok(V.load_verdicts(b), p, bp):
        return None
    blank = original(b, bp) or resolve_blank(bp)
    if blank is None:
        return {"form": b, "status": "no blank"}
    try:
        pub, _groups = widget_boxes(blank)
    except Exception as e:  # unreadable blank
        return {"form": b, "status": f"blank error {type(e).__name__}"}
    real = []
    pages = set(bp.get("source_pages") or [])
    for s in (bp.get("fields") or {}).values():
        if not isinstance(s, dict):
            continue
        kind = "printed" if is_printed(s) else ("choice" if (s.get("widgets") or (s.get("widget") or {}).get("widget_type") in ("checkbox", "radiobutton")) else "text")
        how = (s.get("x_petey_added") or {}).get("source") or ("added in review" if s.get("x_petey_added") else "publisher")
        for w in widgets(s):
            if w.get("rect") and w.get("page"):
                real.append({"page": w["page"], "rect": w["rect"], "kind": kind, "how": how})
    # pages with no saved field are left out: a form's extra copies (W-2, 1099-R: the blueprint holds one copy, the
    # others are listed in source_pages) would count every one of their boxes as removed
    have = {x["page"] for x in real}
    c = Counter()
    c["pub on empty pages"] = sum(1 for x in pub if x["page"] in pages and x["page"] not in have)
    pub = [x for x in pub if x["page"] in have]
    if not pub:
        return {"form": b, "status": "flat", "fields": len(real)}
    by_page_p, by_page_r = defaultdict(list), defaultdict(list)
    for x in pub:
        by_page_p[x["page"]].append(x)
    for x in real:
        by_page_r[x["page"]].append(x)
    for pg in set(by_page_p) | set(by_page_r):
        ps, rs = by_page_p.get(pg, []), by_page_r.get(pg, [])
        m = match([x["rect"] for x in ps], [x["rect"] for x in rs])
        # second pass over what is left: a saved box overlapping a publisher box at IoU >= RESHAPE, or centred inside
        # it, is that box redrawn (a checkbox put on its printed square, a line's height changed), not one removed
        # and one added
        left_p = [i for i in range(len(ps)) if i not in m]
        left_r = [j for j in range(len(rs)) if j not in {j for j, _ in m.values()}]
        pairs = sorted(((iou(ps[i]["rect"], rs[j]["rect"]), i, j) for i in left_p for j in left_r), reverse=True)
        for v, i, j in pairs:
            if i in m or j in {jj for jj, _ in m.values()}:
                continue
            if v >= RESHAPE or inside(rs[j]["rect"], ps[i]["rect"]):
                m[i] = (j, -1.0)
        hit_r = {j for j, _ in m.values()}
        for i, x in enumerate(ps):
            if i in m:
                j, v = m[i]
                c["same" if v >= SAME else "moved" if v >= MATCH else "reshaped"] += 1
                if (x["kind"] == "text") != (rs[j]["kind"] in ("text", "printed")):
                    c["kind changed"] += 1
            else:
                c["removed"] += 1
                c[f"removed:{x['kind']}"] += 1
        for j, x in enumerate(rs):
            if j not in hit_r:
                c["added"] += 1
                c[f"added:{x['kind']}"] += 1
                c[f"added how:{x['how']}"] += 1
    return {"form": b, "status": "widgets", "pub": len(pub), "fields": len(real), **c}


def pct(a, b):
    return f"{a / b:.1%}" if b else "-"


def report(name, rows):
    pub = sum(r["pub"] for r in rows); fields = sum(r["fields"] for r in rows)
    same = sum(r.get("same", 0) for r in rows); moved = sum(r.get("moved", 0) for r in rows)
    reshaped = sum(r.get("reshaped", 0) for r in rows)
    removed = sum(r.get("removed", 0) for r in rows); added = sum(r.get("added", 0) for r in rows)
    kind = sum(r.get("kind changed", 0) for r in rows)
    tp = same + moved + reshaped
    t5 = same + moved
    exact5 = sum(1 for r in rows if not any(r.get(k) for k in ("removed", "added", "reshaped")))
    P_, R_ = tp / max(pub, 1), tp / max(fields, 1)
    exact = sum(1 for r in rows if not r.get("removed") and not r.get("added"))
    untouched = sum(1 for r in rows if not any(r.get(k) for k in ("removed", "added", "moved", "reshaped")))
    sub = lambda pre: dict(sorted(((k.split(":", 1)[1], sum(r.get(k, 0) for r in rows))
                                   for k in {k for r in rows for k in r if k.startswith(pre)}), key=lambda t: -t[1]))
    out = [f"== {name}: {len(rows)} structure-checked forms with publisher widgets ==",
           f"publisher boxes {pub:,}; saved fields (boxes) {fields:,}",
           f"at IoU {MATCH} only (the 2026-11-12 method): precision {pct(t5, pub)}; recall {pct(t5, fields)}; "
           f"F1 {2 * t5 / max(pub + fields, 1):.1%}; forms exactly right {exact5} of {len(rows)}",
           f"(matched counts reshaped) publisher boxes that are real fields (precision) {pct(tp, pub)}; real fields with a publisher box "
           f"(recall) {pct(tp, fields)}; F1 {2 * P_ * R_ / max(P_ + R_, 1e-9):.1%}",
           f"forms with every field found and nothing extra: {exact} of {len(rows)}; "
           f"of those, also no box moved or reshaped: {untouched}",
           "what happened to the fields, per saved field:",
           f"  kept as published (IoU >= {SAME})   {same:>7,}  {pct(same, fields)}",
           f"  moved / resized (IoU {MATCH}-{SAME})   {moved:>7,}  {pct(moved, fields)}",
           f"  reshaped (IoU {RESHAPE}-{MATCH} or inside)  {reshaped:>7,}  {pct(reshaped, fields)}",
           f"  added (no publisher box)        {added:>7,}  {pct(added, fields)}",
           f"  publisher boxes removed         {removed:>7,}  ({pct(removed, pub)} of publisher boxes)",
           f"  kind changed (text <-> choice)  {kind:>7,}  ({pct(kind, tp)} of matched)",
           f"added, by kind: {sub('added:')}",
           f"added, by how they got in: {sub('added how:')}  ('publisher': a publisher box moved far or reshaped, "
           f"past the reshape pass: its old box counts as removed)",
           f"removed, by kind: {sub('removed:')}",
           f"publisher boxes on pages the blueprint leaves empty (extra copies), not counted: "
           f"{sum(r.get('pub on empty pages', 0) for r in rows):,}",
           "forms with the most changes (form, publisher boxes, fields, moved, reshaped, added, removed):"]
    worst = sorted(rows, key=lambda r: -(r.get("added", 0) + r.get("removed", 0) + r.get("moved", 0) + r.get("reshaped", 0)))[:12]
    out += [f"  {r['form']} {r['pub']} {r['fields']} {r.get('moved', 0)} {r.get('reshaped', 0)} {r.get('added', 0)} {r.get('removed', 0)}"
            for r in worst]
    return out


if __name__ == "__main__":
    ids = sorted(blueprint_paths())
    with ProcessPoolExecutor(6) as ex:
        res = [r for r in ex.map(one, ids, chunksize=8) if r]
    wid = [r for r in res if r["status"] == "widgets"]
    flat = [r for r in res if r["status"] == "flat"]
    other = Counter(r["status"] for r in res if r["status"] not in ("widgets", "flat"))
    bulk = [r for r in wid if r["form"].startswith("bulk__")]
    manual = [r for r in wid if not r["form"].startswith("bulk__")]
    out = [f"{len(res)} structure-checked forms: {len(wid)} with publisher widgets, {len(flat)} flat "
           f"({sum(r['fields'] for r in flat):,} fields), other {dict(other)}",
           f"flat forms by section: {dict(Counter(r['form'].split('__')[0] for r in flat).most_common())}",
           f"manual forms with widgets by section: "
           f"{dict(Counter(r['form'].split('__')[0] for r in manual).most_common())}", ""]
    out += report("bulk", bulk) + [""] + report("manual", manual) + [""] + report("all", wid)
    (HERE / "label_quality.txt").write_text("\n".join(out) + "\n")
    keys = ["form", "pub", "fields", "same", "moved", "reshaped", "added", "removed", "kind changed"]
    with open(HERE / "per_form.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(keys)
        for r in wid:
            w.writerow([r.get(k, 0) for k in keys])
    print("\n".join(out))
