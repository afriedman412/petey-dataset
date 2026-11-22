"""When each form was last looked at on the review page (Andrew, 2026-11-20, after a queue of forms "not opened since
11-18" turned out to hold forms he had looked at: nothing recorded an opening, a working copy's save leaves no history,
and edits carry the structure stamp forward without changing its date). A review record of its own, like `to_edit`:

    runs/hand_review/seen.json    {review id: {"opened": "YYYY-mm-dd HH:MM:SS", "saved": "YYYY-mm-dd HH:MM:SS"}}

`opened`: the page switched to the form (picker, link, address bar, a reload on it). `saved`: its working copy saved
into the blueprint, or "accept structure". Information only: nothing that counts validated forms reads it.
"""
from __future__ import annotations

import datetime
import threading
from pathlib import Path
from typing import Optional

from petey_dataset import HAND_REVIEW, ignored_pages

RECORD = HAND_REVIEW / "seen.json"
KINDS = ("opened", "saved")
_LOCK = threading.Lock()
_CACHE: dict = {}


def load(record: Optional[Path] = None) -> dict:
    """The record, read again only when the file changed (the listing asks once a form)."""
    record = record or RECORD
    try:
        m = record.stat().st_mtime_ns
    except FileNotFoundError:
        return {}
    hit = _CACHE.get(record)
    if not hit or hit[0] != m:
        _CACHE[record] = hit = (m, ignored_pages.load(record))
    return hit[1]


def touch(bid: str, kind: str, record: Optional[Path] = None) -> dict:
    """Note that the form was opened or saved now; the form's entry back."""
    if kind not in KINDS:
        raise ValueError(f"not one of {KINDS}: {kind!r}")
    record = record or RECORD
    with _LOCK:
        rec = dict(load(record))
        rec[bid] = {**rec.get(bid, {}), kind: datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        ignored_pages._write(rec, record)
    return rec[bid]


def last(bid: str, record: Optional[Path] = None) -> Optional[str]:
    """The later of the form's opened and saved, or None."""
    e = load(record).get(bid) or {}
    return max((e[k] for k in KINDS if e.get(k)), default=None)
