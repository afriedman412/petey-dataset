"""Review-page links for replies and docs (Andrew, 2026-11-08: "codify the ability to link to fields, pages and forms
inline"): each argument after the form prints one markdown link, checked against the running review page.

    venv/bin/python scripts/link.py acord125               # the form
    venv/bin/python scripts/link.py acord125 p2 2_8        # its page 2 and its field 2_8 (id or name)
    venv/bin/python scripts/link.py lib__i130 p4-G3 --tab grids

The form is a review id (lib__acord125) or a blueprint name (acord125, ambiguous when several editions are listed).
Pages (p2) and fields (an id or a name) are checked on the Review tab; grid, block and group keys on the other tabs
are not checked. Rules for when to link: docs/LINKS.md. Standard library only (no petey imports)."""
import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "http://localhost:5005"
TABS = ("review", "grids", "blocks", "groups", "add", "audit")


def url(form_id: str, key: str = "", tab: str = "review") -> str:
    return f"{BASE}/#{tab}/{form_id}" + (f"/{urllib.parse.quote(key, safe='')}" if key else "")


def resolve(form: str, listing: list[dict]) -> str:
    """A review id for a review id or a blueprint name; ValueError naming the editions when the name is ambiguous."""
    if any(b["id"] == form for b in listing):
        return form
    hits = [b["id"] for b in listing if b.get("form") == form]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"{form}: " + (f"several editions, pick one: {', '.join(sorted(hits))}" if hits else "not on the review page"))


def link(form_id: str, key: str, detail: dict | None, tab: str = "review") -> str:
    """One markdown link. `detail` (the form's /api/review record) checks a page or field key and labels a field by
    the code the review page shows (<blueprint stem>_<id>); None skips the check."""
    if not key:
        return f"[{form_id}]({url(form_id, tab=tab)})"
    m = re.fullmatch(r"p(\d+)", key)
    if detail is None or (tab != "review" and not m):
        return f"[{form_id} {key}]({url(form_id, key, tab)})"
    if m and not any(f["id"] == key or f["name"] == key for f in detail["fields"]):
        if not any(p["page"] == int(m[1]) for p in detail["pages"]):
            raise ValueError(f"{form_id}: no page {m[1]} (pages 1-{len(detail['pages'])})")
        return f"[{form_id} p{m[1]}]({url(form_id, key, tab)})"
    f = next((f for f in detail["fields"] if str(f["id"]) == key or f["name"] == key), None)
    if f is None:
        raise ValueError(f"{form_id}: no field {key}")
    code = f"{Path(detail['path']).stem}_{f['id']}"
    return f"[{code}]({url(form_id, str(f['id']), tab)})"


def _get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.load(r)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("form")
    ap.add_argument("keys", nargs="*", help="p<n> for a page, a field id or name, a grid / block / group id")
    ap.add_argument("--tab", default="review", choices=TABS)
    a = ap.parse_args(argv)
    try:
        form_id = resolve(a.form, _get("/api/blueprints"))
        detail = _get(f"/api/review/{urllib.parse.quote(form_id)}") if a.keys else None
    except urllib.error.URLError as e:
        print(f"review page not answering at {BASE} ({e.reason}); links unchecked", file=sys.stderr)
        for k in a.keys or [""]:
            print(link(a.form, k, None, a.tab))
        return 1
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    bad = 0
    for k in a.keys or [""]:
        try:
            print(link(form_id, k, detail, a.tab))
        except ValueError as e:
            print(e, file=sys.stderr); bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
