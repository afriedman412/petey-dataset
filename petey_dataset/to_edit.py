"""Forms marked to edit (Andrew, 2026-11-20: "maybe we need a new TO EDIT marker"): a form to look at again, kept apart
from its structure stamp, so queuing a form for another look no longer means taking its STRUCTURE VALIDATED back (the
review queues of 11-14 to 11-16 did, which also pulled the forms out of the key, the training data and the counts).
A review record, like `ignored_forms`, so the blueprints and the per-form records are left alone (a working copy's
discard puts the per-form record back; this file is not part of it):

    runs/hand_review/to_edit.json    {review id: {"why": "...", "when": "YYYY-mm-dd HH:MM:SS"}}

Nothing that counts validated forms reads it. The review page shows the mark on the home page (a column, the filter,
the counts) and in the header, where it can be set or cleared by hand; "accept structure" clears it.
"""
from __future__ import annotations

import datetime
import threading
from pathlib import Path
from typing import Iterable, Optional

from petey_dataset import HAND_REVIEW, ignored_pages

RECORD = HAND_REVIEW / "to_edit.json"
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


def mark(bids: Iterable[str], why: str, record: Optional[Path] = None) -> int:
    """Mark forms to edit (a queue's description, or "by hand"); a form already marked keeps its first mark. How many
    were newly marked."""
    record = record or RECORD
    why = " ".join((why or "").split()) or "by hand"
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _LOCK:
        rec = dict(load(record))
        new = [b for b in dict.fromkeys(bids) if b not in rec]
        for b in new:
            rec[b] = {"why": why, "when": now}
        if new:
            ignored_pages._write(rec, record)
    return len(new)


def clear(bid: str, record: Optional[Path] = None) -> bool:
    """Take the mark off a form (done with it). Whether it was marked."""
    record = record or RECORD
    with _LOCK:
        rec = dict(load(record))
        if rec.pop(bid, None) is None:
            return False
        ignored_pages._write(rec, record)
    return True
