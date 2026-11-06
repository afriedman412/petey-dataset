"""CommonForms against our forms (Andrew, 2026-11-06: "a commonforms badge for pages that are in commonforms ... so I
have a sense of what to prioritize when I'm tagging"). CommonForms (WACV 2026) is the data FFDNet and FFDetr were
trained on: ~59k PDFs from the 2021 Common Crawl, the crawl our SafeDocs forms (ids ending sd_<url id>) come from.
No other source can be in it.

Two files, in git: runs/benchmark/commonforms_pages.json (every CommonForms page by split: document id -> 0-based
pages) and runs/benchmark/commonforms_safedocs.json (SafeDocs url id -> CommonForms document id, for every fetched
SafeDocs form that is a CommonForms document; `build_links` rewrites it from the fetch records, which are not in
git, after a new SafeDocs fetch)."""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path
from typing import Optional

import petey_dataset as D

PAGES = D.BENCHMARK / "commonforms_pages.json"
LINKS = D.BENCHMARK / "commonforms_safedocs.json"
SPLITS = ("train", "valid", "test")
_cache: dict = {}


def _read(path: Path) -> dict:
    try:
        mt = path.stat().st_mtime
    except OSError:
        return {}
    if _cache.get(path, (None,))[0] != mt:
        _cache[path] = (mt, json.loads(path.read_text()))
    return _cache[path][1]


def for_form(bid: str, pages: Path = PAGES, links: Path = LINKS) -> Optional[dict]:
    """{split, pages: [1-based page numbers]} when the form is a CommonForms document, else None."""
    m = re.search(r"sd_(\d+)$", bid)
    doc = m and (_read(links).get("links") or {}).get(m.group(1))
    if not doc:
        return None
    splits = _read(pages).get("splits") or {}
    for s in SPLITS:
        if doc in (splits.get(s) or {}):
            return {"split": s, "pages": [p + 1 for p in splits[s][doc]]}
    return None


def build_links(records: str = str(D.RUNS / "acquisition" / "safedocs" / "fetched*.jsonl"), pages: Path = PAGES,
                links: Path = LINKS) -> int:
    """Rewrite the url id -> CommonForms document file from the SafeDocs fetch records; the number of links."""
    docs = set().union(*((_read(pages).get("splits") or {}).get(s) or {} for s in SPLITS))
    out = {}
    for p in sorted(glob.glob(records)):
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            doc = str(r.get("file_name") or "").split(".")[0]
            if r.get("url_id") and doc in docs:
                out[str(r["url_id"])] = doc
    links.write_text(json.dumps({"why": "SafeDocs url id -> CommonForms document id (petey_dataset.commonforms)",
                                 "links": dict(sorted(out.items()))}, indent=0))
    return len(out)
