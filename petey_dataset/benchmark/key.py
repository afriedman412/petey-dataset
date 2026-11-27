"""The flat-structure benchmark's answer key (Andrew, 2026-10-30: "let's build it for the data we have and the guidelines
we have"): one JSON a page, from the validated blueprints, in the same shape a system under test hands in
(`benchmark_score.py` reads both). Blocks and grids are not scored (2026-10-30), so not in the key.

A page's key:

    {"page_id": "bm__sd_531654__p1", "form": "bm__sd_531654", "page": 1, "set": "government (corpus)",
     "source_pdf": ..., "size": [w, h],
     "fields": [{"id", "rect": [x0, y0, x1, y1], "kind": "text" | "choice" | "printed", "open": true}],
                                           points, top left origin; `open` (2026-11-20, cells.py): a text field the
                                           page draws no box of its own around, scored height-free
     "groups": [[field id, ...]]}          the fields that make one answer: an option group's boxes (choice), a Split
                                           Field's parts (text). What a grouping is, is not graded (2026-10-30)

What the guidelines say, as read here (docs/BENCHMARK_JUDGEMENT_QS.md, Decided):

    fields     every box of a validated blueprint on the page; a checkbox typed in a text box (a converted field) is
               choice. The key stays as the publisher cut it (combs whole). Types follow the page (2026-11-01): an
               option group's boxes are choice, and so is a text field drawn as a small square (5-16 pt, Y / N boxes
               included), unless it is a comb's cell or in a text group (`as_seen`)
    printed    (2026-10-31, Andrew: "anything that is expected to be hand-written -- signatures, printed names, etc.")
               text fields tagged x_petey_printed on the blueprint (Andrew, 2026-10-31: "printed types should move
               to blueprints, they are fields"), set on the printed sheet or the Review tab; initials printed, signing
               dates and titles text
    groups     option groups of two or more boxes; Split Fields as tagged on the Groups tab (x_petey_entity) whose
               kind counts in the taxonomy (petey_dataset/split_types.py: dates, phones, ID numbers; 2026-11-04,
               a tagged name or address is not a split value). Library forms validated before the tag existed
               carry none

Pages: forms the review page counts as STRUCTURE VALIDATED ("accept structure", file unchanged since; 2026-10-31); a
form validated (every name accepted) without it waits for its S (Andrew, 2026-11-04: "leave them out until they get an
S"; "structural is all that matters for the benchmark"), in
the benchmark's sets (library, first batch, business, government, municipal, big publishers, hand-picked, finance,
private);
at most `PER_FORM` pages a form, those with the most fields, after the pages ignored on the review page are left out
(petey_dataset.ignored_pages, 2026-10-31). Fields ignored on a chosen page (petey_dataset.ignored_fields, 2026-11-03:
fields stacked in one open area with no printed line between them) leave the key, groups included; their boxes stay
as the page's `"ignored": [[x0, y0, x1, y1], ...]`, where the scorer leaves a system's boxes out too. The pick is made
before they are left out, so the pages stay the same. Nothing is written to the blueprints.

The pick is permanent (Andrew, 2026-11-04: "the benchmark pages should be stable between builds"; "all that building
the key should do is select pages from new forms and encode them to the appropriate set"): runs/benchmark/picks.json
records each form's key pages and tuning pages the first time the form is built (seeded from the indexes as they
stood on 2026-11-04), and later builds take the pick from there, whatever the pages' field counts are now, and whether
or not the form still has its S (counted and printed, not acted on). A form ignored on the review page is left out
whether or not it was picked (Andrew, 2026-11-21: "ignored is ignored, stays out of everything"); its pick stays in
the record, so it comes back as it was if un-ignored. A picked page is still
left out of the encoding while it is ignored on the review page, and comes back when it is not; nothing replaces it.

    PYTHONPATH=. venv/bin/python eval/benchmark_key.py [--pdfs] [--forms ID ...] [--spare] [--picks FILE]

`--spare` (2026-11-03): the tuning set instead, in the same shape: the same validated forms' OTHER pages (past the
`PER_FORM` picked for the key) with `SPARE_MIN` fields or more, written to runs/benchmark/dev_key. Andrew: the
benchmark is for validation only; the light path is tuned on these.

Writes runs/benchmark/key/<page id>.json and index.json; `--pdfs` also writes each page as its own flat PDF with no
widgets and no metadata (runs/benchmark/key/pages/<page id>.pdf): the system's input.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Optional

import petey_dataset as D
from petey_dataset.benchmark import cells

OUT = D.KEY
DEV_OUT = D.DEV_KEY
PICKS = D.PICKS
PER_FORM = 2
SPARE_MIN = 10
CHOICE = ("checkbox", "radiobutton")


def _manual_ids() -> set:
    """The hand-picked forms' ids in the publishers' download list (sector "manual")."""
    if not hasattr(_manual_ids, "ids"):
        f = D.RUNS / "acquisition" / "publishers" / "fetched.jsonl"
        _manual_ids.ids = {r["url_id"] for r in map(json.loads, f.open()) if r.get("sector") == "manual"} if f.exists() else set()
    return _manual_ids.ids


def _set_of(bid: str, business: set, gov: set) -> Optional[str]:
    if bid in business:
        return "business"
    # the 2026-11-03 evening section (nov3__pb_<id>) keeps each form's set: hand-picked or big publishers
    if bid.startswith("nov3__pb_"):
        return "hand-picked" if bid[len("nov3__pb_"):] in _manual_ids() else "big publishers"
    for pre, name in (("fin__", "finance"), ("pv__", "private"), ("mg__", "hand-picked"),
                      ("bm__pb_", "big publishers"), ("bm__mu_", "municipal")):
        if bid.startswith(pre):
            return name
    if bid in gov:
        return "government (corpus)"
    if bid.startswith("fl__sd_"):
        return "first batch"
    if bid.startswith("lib__"):
        return "library"
    # scraped forms Andrew validated (Andrew, 2026-11-12: "lets give them sides"): their val / test pages are scored
    if bid.startswith(("bulk__", "wild__", "safe__")):
        return "scraped"
    # the 2026-11-25 dense / unusual-style sweep (Andrew, 2026-11-26: "ingest them all ... a new review section")
    if bid.startswith("dense__"):
        return "dense sweep"
    return None


def _kind(spec: dict, w: dict) -> str:
    # an option group's boxes are choices however the publisher drew them (text widgets to type an X in)
    if w.get("widget_type") in CHOICE or spec.get("type") == "boolean" or spec.get("widgets"):
        return "choice"
    return "printed" if D.is_printed(spec) else "text"


SQUARE = (5.0, 16.0)       # points: a box this size each way, about square, looks like a checkbox on the page
COMB_GAP = 3.0             # points: three or more such boxes this close along a line are a comb's cells


def _square(r: list) -> bool:
    w, h = r[2] - r[0], r[3] - r[1]
    return SQUARE[0] <= w <= SQUARE[1] and SQUARE[0] <= h <= SQUARE[1] and 0.7 <= w / h <= 1.4


def comb_cells(rects: dict[str, list]) -> set[str]:
    """The ids among `rects` (small squares on one page) that sit in a run of three or more alike boxes along a line,
    each within `COMB_GAP` of the next: a comb's cells, not checkboxes."""
    out: set[str] = set()
    ids = sorted(rects, key=lambda i: rects[i][0])
    for i in ids:
        run, last = [i], rects[i]
        for j in ids:
            r = rects[j]
            if j in run or r[0] < last[2] - 1 or r[0] - last[2] > COMB_GAP:
                continue
            if abs((r[3] - r[1]) - (last[3] - last[1])) <= 1.5 and min(r[3], last[3]) - max(r[1], last[1]) >= \
                    0.5 * (last[3] - last[1]):
                run.append(j)
                last = r
        if len(run) >= 3:
            out.update(run)
    return out


def as_seen(page: dict) -> int:
    """Type by what the page shows (Andrew, 2026-11-01: "let's just make everything that looks like a checkbox a
    checkbox"; a Y / N text box and a checkbox look the same): a text field drawn as a small square becomes choice,
    unless it is a comb's cell or part of a text group. Printed fields keep their type. How many it changed."""
    in_group = {f for g in page["groups"] for f in g}
    sq = {f["id"]: f["rect"] for f in page["fields"] if f["kind"] == "text" and _square(f["rect"])}
    keep = comb_cells({f["id"]: f["rect"] for f in page["fields"] if _square(f["rect"])}) | in_group
    n = 0
    for f in page["fields"]:
        if f["id"] in sq and f["id"] not in keep:
            f["kind"] = "choice"
            n += 1
    return n


def in_key(v: dict, p: Path) -> bool:
    """The form's structure validated and the file unchanged since: the S, whatever its names (2026-11-04)."""
    s = D.structure(v, p)
    return bool(s and not s["stale"])


def pick_pages(keys: dict[int, dict], spare: bool = False) -> list[int]:
    """The key's pages of a form: the `PER_FORM` with the most fields (ties: the earlier page). `spare`: the rest, those
    with `SPARE_MIN` fields or more (the tuning set)."""
    order = sorted(keys, key=lambda pg: (-len(keys[pg]["fields"]), pg))
    if not spare:
        return order[:PER_FORM]
    return [pg for pg in order[PER_FORM:] if len(keys[pg]["fields"]) >= SPARE_MIN]


def load_picks(path: Path = PICKS, key_out: Path = OUT, dev_out: Path = DEV_OUT) -> dict:
    """The permanent pick, {form: {"key": [pages], "spare": [pages]}}. With no record yet, seeded from the indexes
    already built (the sets as they stand), so the first build under the record changes no page."""
    if path.exists():
        return json.loads(path.read_text())
    picks: dict = {}
    for name, d in (("key", key_out), ("spare", dev_out)):
        ix = d / "index.json"
        if not ix.exists():
            continue
        for x in json.loads(ix.read_text()):
            bid, pg = x["page_id"].rsplit("__p", 1)
            picks.setdefault(bid, {"key": [], "spare": []})[name].append(int(pg))
    return picks


def picked(bid: str, keys: dict[int, dict], picks: dict) -> dict:
    """A form's pick: as recorded, else made now from `keys` (both sets at once, so the key build and the tuning build
    agree whichever runs first) and recorded in `picks`."""
    if bid not in picks:
        picks[bid] = {"key": pick_pages(keys), "spare": pick_pages(keys, spare=True)}
    return picks[bid]


def drop_ignored(page: dict, ids) -> int:
    """Leave the ignored fields out of a page's key (petey_dataset.ignored_fields): out of its fields and groups (a
    group left with one field is no group), their boxes kept as `ignored`. How many left."""
    ids = {str(i) for i in ids}
    gone = [f for f in page["fields"] if f["id"] in ids]
    if not gone:
        return 0
    page["fields"] = [f for f in page["fields"] if f["id"] not in ids]
    page["groups"] = [g for g in ([f for f in g if f not in ids] for g in page["groups"]) if len(g) >= 2]
    page["ignored"] = page.get("ignored", []) + [f["rect"] for f in gone]
    return len(gone)


def page_keys(bp: dict, entities: list[dict] = ()) -> dict[int, dict]:
    """{page: {fields, groups}} for one blueprint. `entities`: Split Fields as `petey_dataset.split_values` gives them
    ([{fields: [code, ...]}])."""
    fields = {n: s for n, s in (bp.get("fields") or {}).items() if isinstance(s, dict)}
    out: dict[int, dict] = collections.defaultdict(lambda: {"fields": [], "groups": []})
    by_code: dict[str, list[str]] = {}             # a field's code -> its box ids (an option group: one a box)
    page_of: dict[str, int] = {}
    for n, s in fields.items():
        code = str(s.get("x_petey_id") if s.get("x_petey_id") is not None else n)
        ws = ({f"{code}.{k}": w for k, w in s["widgets"].items()} if s.get("widgets")
              else {code: s["widget"]} if s.get("widget") else {})
        ids = []
        for i, w in ws.items():
            if not w.get("rect") or w.get("page") is None:
                continue
            p = int(w["page"])
            out[p]["fields"].append({"id": i, "rect": [round(float(x), 2) for x in w["rect"]], "kind": _kind(s, w)})
            page_of[i] = p
            ids.append(i)
        by_code[code] = ids
        on = collections.defaultdict(list)
        for i in ids:
            on[page_of[i]].append(i)
        if s.get("widgets"):
            for p, g in on.items():
                if len(g) >= 2:
                    out[p]["groups"].append(g)
    for e in entities:
        on = collections.defaultdict(list)
        for c in e["fields"]:
            for i in by_code.get(str(c), []):
                on[page_of[i]].append(i)
        for p, g in on.items():
            if len(g) >= 2:
                out[p]["groups"].append(g)
    for page in out.values():
        as_seen(page)
    return dict(out)


def candidates() -> list[tuple[str, str]]:
    """[(review id, set)] of the forms in the benchmark's sets."""
    R = D.RUNS / "acquisition" / "safedocs"
    business = {f["review_id"] for f in json.loads((R / "business_set.json").read_text())["forms"]} \
        if (R / "business_set.json").exists() else set()
    gov = {"bm__sd_" + json.loads(ln)["url_id"] for ln in (R / "staged_gov.jsonl").read_text().splitlines() if ln} \
        if (R / "staged_gov.jsonl").exists() else set()
    return [(b, s) for b in D.blueprint_paths() if (s := _set_of(b, business, gov))]


def write_page_pdf(blank: Path, page: int, dst: Path) -> list[float]:
    """The page alone, flat (widget appearances baked in, widgets and annotations gone), no metadata. Its size."""
    import pymupdf
    src = pymupdf.open(blank)
    if any(True for p in src for _ in p.widgets()) or any(True for p in src for _ in p.annots()):
        src.bake(annots=False, widgets=True)
    doc = pymupdf.open()
    doc.insert_pdf(src, from_page=page - 1, to_page=page - 1)
    for p in doc:
        for w in list(p.widgets()):
            p.delete_widget(w)
        for a in list(p.annots()):
            p.delete_annot(a)
    doc.set_metadata({})
    doc.del_xml_metadata()
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst, garbage=3, deflate=True)
    return [round(doc[0].rect.width, 2), round(doc[0].rect.height, 2)]


def main() -> int:
    from petey_dataset import ignored_fields, ignored_forms, ignored_pages
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--forms", nargs="*", help="review ids (default: every validated form in the sets)")
    ap.add_argument("--pdfs", action="store_true", help="also write each page's flat PDF")
    ap.add_argument("--out", type=Path, help="default runs/benchmark/key (--spare: runs/benchmark/dev_key)")
    ap.add_argument("--spare", action="store_true", help="the tuning set: the other pages of the same forms")
    ap.add_argument("--picks", type=Path, default=PICKS, help="the permanent page pick (default runs/benchmark/picks.json)")
    args = ap.parse_args()
    args.out = args.out or (DEV_OUT if args.spare else OUT)
    paths = D.blueprint_paths()
    todo = [(b, s) for b, s in candidates() if not args.forms or b in args.forms]
    index, skipped, notes = [], collections.Counter(), collections.Counter()
    picks, new_picks = load_picks(args.picks), 0
    record = D.printed_record()
    ignored, ignored_f = ignored_pages.load(), ignored_forms.load()
    ignored_fl = ignored_fields.load()
    proposed = json.loads(D.PRINTED_CANDIDATES.read_text()) if D.PRINTED_CANDIDATES.exists() else {}
    unconfirmed = 0
    for bid, sset in todo:
        old = bid in picks                               # picked before: encoded whatever its standing now
        if bid in ignored_f:                             # the whole form ignored on the review page, picked or not
            skipped["form ignored"] += 1                 # (2026-11-03; 2026-11-21: "ignored is ignored")
            continue
        v = D.load_verdicts(bid)
        if not old and not v.get("verdicts") and not v.get("structure"):
            skipped["not reviewed"] += 1
            continue
        p = D.working_path(bid, paths)
        bp = D.load(p)
        if not old and not in_key(v, p):
            skipped["no structure check"] += 1
            continue
        if old and not in_key(v, p):
            notes["picked forms whose S is stale or gone"] += 1
        keys = page_keys(bp, D.split_values(bp))
        for pg in [pg for pg in keys if f"{bid}__p{pg}" in ignored]:      # ignored on the review page, before the pick
            del keys[pg]
            skipped["pages ignored"] += 1
        pick = picked(bid, keys, picks)
        new_picks += not old
        pages = [pg for pg in pick["spare" if args.spare else "key"] if pg in keys]
        notes["picked pages ignored or without fields now"] += len(pick["spare" if args.spare else "key"]) - len(pages)
        blank = D.resolve_blank(bp)
        for pg in sorted(pages):
            pid = f"{bid}__p{pg}"
            k = {"page_id": pid, "form": bid, "page": pg, "set": sset, "source_pdf": bp.get("source_pdf"),
                 "size": None, **keys[pg]}
            skipped["fields ignored"] += drop_ignored(k, ignored_fl.get(pid, {}))
            if pid in proposed and pid not in record:
                unconfirmed += 1
            if args.pdfs:
                if blank is None:
                    skipped["no blank for the page PDF"] += 1
                else:
                    k["size"] = write_page_pdf(blank, pg, args.out / "pages" / f"{pid}.pdf")
            if (page_pdf := args.out / "pages" / f"{pid}.pdf").exists():
                notes["open-line text fields"] += cells.mark_open(k, page_pdf)
            else:
                notes["pages with no page PDF: open lines not marked"] += 1
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{pid}.json").write_text(json.dumps(k, indent=1))
            index.append({"page_id": pid, "set": sset, "fields": len(k["fields"]), "groups": len(k["groups"]),
                          "printed": sum(f["kind"] == "printed" for f in k["fields"])})
    args.out.mkdir(parents=True, exist_ok=True)               # a build with no pages still writes its (empty) index
    (args.out / "index.json").write_text(json.dumps(index, indent=1))
    if new_picks or not args.picks.exists():
        args.picks.parent.mkdir(parents=True, exist_ok=True)
        args.picks.write_text(json.dumps(picks, indent=1, sort_keys=True))
    by = collections.defaultdict(collections.Counter)
    for x in index:
        by[x["set"]].update({"pages": 1, "fields": x["fields"], "groups": x["groups"], "printed": x["printed"]})
    forms = collections.Counter(s for _f, s in {(x["page_id"].rsplit("__p", 1)[0], x["set"]) for x in index})
    print(f"{len(index)} pages from {sum(forms.values())} forms -> {args.out}")
    for s, c in sorted(by.items(), key=lambda kv: -kv[1]["pages"]):
        print(f"  {s:22} forms {forms[s]:4}  pages {c['pages']:5}  fields {c['fields']:6}  groups {c['groups']:5}"
              f"  printed {c['printed']:4}")
    print("left out:", dict(skipped))
    print(f"{new_picks} forms picked for the first time; {len(picks)} forms in the pick ({args.picks})")
    if any(notes.values()):
        print("picked and kept:", {k: n for k, n in notes.items() if n})
    if unconfirmed:
        print(f"{unconfirmed} pages with printed candidates not confirmed on the printed sheet (typed text for now)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
