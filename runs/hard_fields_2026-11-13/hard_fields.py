"""Hard fields on the test side (2026-11-13: the COCO-start detector trained with the bulk data, rfdetr_v2_both, and
the previous COCO-start model on the same pages; copied from runs/hard_fields_2026-11-10, same difficulty measure).

Difficulty of a key unit = how sure two detectors outside the comparison were of it: FFDetr as downloaded and
FFDNet-S (predictions/*_all, every box with its score, no cut). For each, the best score of a box that matches the unit
under the scorer's own overlap rule; 0 when nothing does. Difficulty = the mean of the two.
Each compared method's hits use the scorer's one-to-one match (same as the fields-found F1).
"""
import collections, json, sys
from pathlib import Path

import petey_dataset as D
from petey_dataset.benchmark.score import IOU, drop_in_ignored, match, overlap, units

PRED = D.BENCHMARK / "predictions"
T = D.RUNS / "training"
OUT = Path(sys.argv[1])
JUDGES = ["ffdetr_all", "ffdnet_s_all"]
METHODS = {"ours v2": "rfdetr_v2_both", "ours old": "rfdetr_coco_1120_v2pages", "ffdnet_l": "ffdnet_l", "gpt": "gpt-6.1-sol", "gemini": "gemini-4-argon",
           "light": "light", "claude": "claude-opus-5"}


def size_bucket(r):
    w, h = r[2] - r[0], r[3] - r[1]
    if w <= 16 and h <= 16:
        return "small square (checkbox)"
    if h < 10:
        return "under 10 pt tall"
    if w < 40:
        return "narrow (under 40 pt)"
    if w > 300:
        return "wide (over 300 pt)"
    return "ordinary"


def unit_rects(page):
    unit, vals, kind = units(page)
    rect = {f["id"]: f["rect"] for f in page.get("fields") or []}
    u = {**vals, **{f: r for f, r in rect.items() if kind[f] == "choice"}}
    whole = {x for x, n in collections.Counter(unit[f] for f in kind if kind[f] != "choice").items() if n >= 2}
    kinds_of = collections.defaultdict(set)
    for f, x in unit.items():
        kinds_of[x].add(kind[f])
    k = {x: ("choice" if x not in vals else ("printed" if kinds_of[x] == {"printed"} else "text")) for x in u}
    return u, whole, k


split = json.load((D.RUNS / "inventory/formats/v2/split.json").open())["split"]
test = [e["page_id"] for e in json.load((D.KEY / "index.json").open()) if split.get(e["page_id"].rsplit("__p", 1)[0]) == "test"]
rows = []
for fold in (0,):
    for pid in test:
        dirs = [d for d in METHODS.values() if d] + JUDGES
        if not all((PRED / d / f"{pid}.json").exists() for d in dirs):
            continue
        key = json.load((D.KEY / f"{pid}.json").open())
        ign = key.get("ignored") or []
        k_units, k_whole, k_kind = unit_rects(key)
        # judges: best matching box score per key unit
        diff = collections.defaultdict(list)
        for j in JUDGES:
            pred = drop_in_ignored(json.load((PRED / j / f"{pid}.json").open()), ign)
            boxes = [(f["rect"], f.get("score", 1.0)) for f in pred.get("fields") or []]
            for u, kr in k_units.items():
                best = 0.0
                for fr, s in boxes:
                    if s > best and fr[0] < kr[2] and kr[0] < fr[2] and fr[1] < kr[3] and kr[1] < fr[3] \
                            and overlap(fr, kr, IOU, u not in k_whole) >= IOU:
                        best = s
                diff[u].append(best)
        hits = {}
        for lab, d in METHODS.items():
            pred = drop_in_ignored(json.load((PRED / d / f"{pid}.json").open()), ign)
            p_units, p_whole, _ = unit_rects(pred)
            hits[lab] = set(match(k_units, p_units, IOU, whole=(k_whole, p_whole)).values())
        for u, r in k_units.items():
            rows.append({"page": pid, "unit": u, "fold": fold, "kind": k_kind[u], "size": size_bucket(r),
                         "split": u in k_whole, "judges": diff[u], "difficulty": sum(diff[u]) / len(diff[u]),
                         "hit": {lab: u in hits[lab] for lab in METHODS}})

OUT.write_text("\n".join(json.dumps(r) for r in rows))
print(f"{len(rows)} key fields on {len({r['page'] for r in rows})} pages")
