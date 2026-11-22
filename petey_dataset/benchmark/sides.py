"""The key by side (petey/docs/PLAN_ONE_SPLIT_2026-11-18.md step A3; the rules: docs/DATASET_RULES.md): every page of
every structure-checked form, on its form's side, in runs/benchmark/train, val and test.

    forms      every form with a fresh structure check (S), whatever section it is in (the old key's "sets" are gone:
               Andrew, 2026-11-22, the sources don't matter for the key); ignored forms out
    pages      every page of the blank, pages with no fields included and marked `"empty": true` (a validated empty
               page really is empty, 2026-11-21); pages ignored on the review page out
    fields     encoded as the two-page key encodes them (petey_dataset.benchmark.key: page_keys, as_seen, ignored
               fields kept as `ignored` boxes, open-line marks from the page PDF)
    side       from the side file (petey_dataset.split); a form with no side yet is left out and counted

A page's file is the two-page key's shape with `side` in place of `set`:

    {"page_id", "form", "page", "side", "source_pdf", "size", "fields", "groups", ["ignored"], ["empty"]}

Each side folder holds its pages' JSONs, index.json, and (`pdfs`) pages/<page id>.pdf, the flat page the system
reads (rewritten only when the blank is newer). A build owns its folders: page files its index no longer lists are
removed. Nothing is written to the blueprints. Run through scripts/update_key.py.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Optional

import petey_dataset as D
from petey_dataset.benchmark import cells
from petey_dataset.benchmark import key as K

SIDES = ("train", "val", "test")


def structure_checked(paths: Optional[dict] = None) -> dict[str, Path]:
    """{form: working path} of every form with a fresh S (the review page's STRUCTURE VALIDATED), ignored forms out."""
    from petey_dataset import ignored_forms
    paths = paths if paths is not None else D.blueprint_paths()
    ign = ignored_forms.load()
    out = {}
    for bid in paths:
        if bid in ign or bid.split("__", 1)[0] == "old":
            continue
        p = D.working_path(bid, paths)
        try:
            if K.in_key(D.load_verdicts(bid), p):
                out[bid] = p
        except Exception:
            continue
    return out


def page_count(blank: Optional[Path]) -> Optional[int]:
    if not blank:
        return None
    import pymupdf
    pymupdf.TOOLS.mupdf_display_errors(False)
    try:
        with pymupdf.open(str(blank)) as doc:
            return len(doc)
    except Exception:
        return None


def form_pages(bid: str, keys: dict[int, dict], n_pages: Optional[int], ignored: set) -> list[tuple[int, dict]]:
    """[(page, {fields, groups})] for every page of a form: the encoded pages, and the blank's pages with no fields
    (empty), pages ignored on the review page out. With no page count (no blank), the encoded pages only."""
    n = max([n_pages or 0, *keys]) if keys or n_pages else 0
    out = []
    for pg in range(1, n + 1):
        if f"{bid}__p{pg}" in ignored:
            continue
        if pg in keys:
            out.append((pg, {"fields": keys[pg]["fields"], "groups": keys[pg]["groups"]}))
        elif n_pages:
            out.append((pg, {"fields": [], "groups": []}))
    return out


def encode(forms: dict[str, Path]) -> dict[str, dict]:
    """{form: {"bp": blueprint, "keys": page_keys, "pages": blank's page count}} for the forms."""
    out = {}
    for bid, p in forms.items():
        bp = D.load(p)
        out[bid] = {"bp": bp, "keys": K.page_keys(bp, D.split_values(bp)), "pages": page_count(D.resolve_blank(bp))}
    return out


def _fresh(pdf: Path, blank: Path) -> bool:
    return pdf.exists() and pdf.stat().st_mtime >= blank.stat().st_mtime


def _size(pdf: Path) -> list[float]:
    import pymupdf
    with pymupdf.open(str(pdf)) as doc:
        return [round(doc[0].rect.width, 2), round(doc[0].rect.height, 2)]


def build(encoded: dict[str, dict], side_of: dict[str, str], out: Path = D.BENCHMARK, pdfs: bool = True) -> dict:
    """Write the side folders under `out` from `encode`'s forms and `side_of` ({form: side}). The counts:
    {"pages": {side: n}, "left out": {...}, "notes": {...}}."""
    from petey_dataset import ignored_fields, ignored_pages
    ign_p, ign_f = set(ignored_pages.load()), ignored_fields.load()
    index = {s: [] for s in SIDES}
    left, notes = collections.Counter(), collections.Counter()
    for bid in sorted(encoded):
        side = side_of.get(bid)
        if side not in SIDES:
            left["forms with no side yet"] += 1
            continue
        e = encoded[bid]
        bp, d = e["bp"], out / side
        if e["pages"] is None:
            notes["forms with no blank: empty pages not known"] += 1
        blank = D.resolve_blank(bp)
        for pg, enc in form_pages(bid, e["keys"], e["pages"], ign_p):
            pid = f"{bid}__p{pg}"
            k = {"page_id": pid, "form": bid, "page": pg, "side": side, "source_pdf": bp.get("source_pdf"),
                 "size": None, "fields": [dict(f) for f in enc["fields"]], "groups": [list(g) for g in enc["groups"]]}
            left["fields ignored"] += K.drop_ignored(k, ign_f.get(pid, {}))
            if not k["fields"]:
                k["empty"] = True
            pdf = d / "pages" / f"{pid}.pdf"
            if pdfs and blank is not None:
                k["size"] = _size(pdf) if _fresh(pdf, blank) else K.write_page_pdf(blank, pg, pdf)
            if pdfs and pdf.exists():
                notes["open-line text fields"] += cells.mark_open(k, pdf)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{pid}.json").write_text(json.dumps(k, indent=1))
            index[side].append({"page_id": pid, "form": bid, "fields": len(k["fields"]), "groups": len(k["groups"]),
                                "printed": sum(f["kind"] == "printed" for f in k["fields"]),
                                "empty": not k["fields"]})
    for side, ix in index.items():
        d = out / side
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.json").write_text(json.dumps(ix, indent=1))
        keep = {x["page_id"] for x in ix}
        for f in [*d.glob("*.json"), *(d / "pages").glob("*.pdf")]:
            if f.name != "index.json" and f.stem not in keep:
                f.unlink()
                notes["stale page files removed"] += 1
    return {"pages": {s: len(ix) for s, ix in index.items()}, "left out": dict(left), "notes": dict(notes)}


def load_side(d: Path) -> dict[str, dict]:
    """{page id: page key} for a side folder (empty when not built yet)."""
    ix = d / "index.json"
    if not ix.exists():
        return {}
    return {x["page_id"]: json.loads((d / f"{x['page_id']}.json").read_text()) for x in json.loads(ix.read_text())}
