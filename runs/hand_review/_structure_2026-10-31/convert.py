"""'accept all' -> STRUCTURE VALIDATED (Andrew, 2026-10-31: "you can apply this status to anything that was validated
in the last couple of days by 'accept all'"). Per form whose record has accepts noted "bulk: accept all" (the button,
2026-10-27 to 10-30): the record copied here first; those accepts taken off (names never looked at), the person's own
verdicts kept; `structure` stamped as of the validation (its `checked` time and file sha, so a form changed since
reads stale, as it did); `checked` dropped (not every name has a verdict now)."""
import json
import shutil
import sys
from pathlib import Path

from petey.validate import hand_review as h

DO = "--do" in sys.argv
HERE = Path(__file__).parent
paths = h.blueprint_paths()
n = removed = before_ok = after_ok = kept_own = 0
for f in sorted(h.OUT.glob("*.json")):
    bid = f.stem
    if bid not in paths:
        continue
    rec = json.loads(f.read_text())
    vs = rec.get("verdicts") or {}
    bulk = [k for k, x in vs.items() if (x.get("note") or "") == "bulk: accept all"]
    if not bulk:
        continue
    p = h.working_path(bid, paths)
    bp = h._load(p)
    before_ok += h.structure_ok(rec, p, bp)
    ck = rec.get("checked") or {}
    new = dict(rec)
    new["verdicts"] = {k: x for k, x in vs.items() if k not in bulk}
    new.pop("checked", None)
    ok = h.structure_ok(rec, p, bp)
    new["structure"] = {"when": ck.get("when") or min(vs[k].get("when") or "" for k in bulk),
                        "blueprint_sha": ck.get("blueprint_sha") or rec.get("blueprint_sha"),
                        "by": "accept all, converted 2026-10-31"}
    # not validated as it stood (fields added since with no verdict: the 10-28/29 re-staging): stale, to look at again
    if not ok and new["structure"]["blueprint_sha"] == h._sha(p):
        new["structure"].update(blueprint_sha=None, note="fields with no verdict when converted")
    after_ok += h.structure_ok(new, p, bp)
    n += 1
    removed += len(bulk)
    kept_own += len(new["verdicts"])
    if DO:
        shutil.copy2(f, HERE / f.name)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(new, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(f)
print(f"{'' if DO else 'DRY RUN: '}{n} forms, {removed} bulk accepts taken off, {kept_own} own verdicts kept; "
      f"benchmark-usable before {before_ok}, after {after_ok}")
