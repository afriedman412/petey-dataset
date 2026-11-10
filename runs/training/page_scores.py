"""Per-page fields-found scores for a prediction folder on the test side, the score split by the source blank
(fillable: widget appearances baked into the page image; flat: no widgets at all), and the worst pages with review
links. Andrew, 2026-11-10: "are we sure the inputs are flat? no publisher data sneaking in?" and "per-page scores".

    venv/bin/python runs/training/page_scores.py rfdetr_ours_1120 [ffdnet_l ...]
"""
import collections, csv, json, sys
import numpy as np
import petey_dataset as D
from petey_dataset.benchmark.score import score_page

PRED = D.BENCHMARK / "predictions"
split = json.load((D.RUNS / "inventory/formats/v2/split.json").open())["split"]
fill = {r["id"]: r["fillable"] for r in csv.DictReader((D.RUNS / "inventory/formats/v2/forms.csv").open())}
test = [e["page_id"] for e in json.load((D.KEY / "index.json").open()) if split.get(e["page_id"].rsplit("__p", 1)[0]) == "test"]


def f1(c):
    p = c["found_hit"] / c["found_found"] if c["found_found"] else 0.0; r = c["found_hit"] / c["found_key"] if c["found_key"] else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


for name in sys.argv[1:]:
    per, by_src = [], collections.defaultdict(collections.Counter)
    for pid in test:
        f = PRED / name / f"{pid}.json"
        if not f.exists():
            continue
        key = json.load((D.KEY / f"{pid}.json").open()); c = score_page(key, json.load(f.open()))
        src = fill.get(pid.rsplit("__p", 1)[0], "?")
        by_src[src] += c; per.append((f1(c), pid, c["found_key"], c["found_hit"], c["found_found"], src))
    fs = np.array([x[0] for x in per])
    print(f"\n{name}: {len(per)} test pages; per-page F1 percentiles 10/25/50/75/90: {np.percentile(fs, [10, 25, 50, 75, 90]).round(3)}; "
          f"pages at or above 0.9: {(fs >= 0.9).mean():.0%}, below 0.7: {(fs < 0.7).mean():.0%}")
    for src, c in sorted(by_src.items()):
        print(f"  source {src:9s} {sum(1 for x in per if x[5] == src):4d} pages, {c['found_key']:6d} key fields: F1 {f1(c):.1%}  "
              f"(P {c['found_hit'] / max(c['found_found'], 1):.1%} R {c['found_hit'] / max(c['found_key'], 1):.1%})")
    print("  worst pages:")
    for F, pid, nk, nh, nf, src in sorted(per)[:8]:
        form, pg = pid.rsplit("__p", 1)
        print(f"    F1 {F:.2f}  {nh}/{nk} found, {nf} boxes, {src:8s} http://localhost:5005/#review/{form}/p{pg}")
