"""The benchmark scorer's full report (fields found, typed right, grouped, splits combined) for prediction folders on
one side of the split, pages every named folder has (so methods compare). The scorer's own score_page and report.

    venv/bin/python runs/training/score_side.py rfdetr_ours_hybrid light ffdnet_l [--side test] [--all-pages]
"""
import argparse, collections, json
from pathlib import Path

import petey_dataset as D
from petey_dataset.benchmark.score import report, score_page

PRED = D.BENCHMARK / "predictions"
split = json.load((D.RUNS / "inventory/formats/v2/split.json").open())["split"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+"); ap.add_argument("--side", default="test"); ap.add_argument("--all-pages", action="store_true")
    a = ap.parse_args()
    pids = [e["page_id"] for e in json.load((D.KEY / "index.json").open()) if split.get(e["page_id"].rsplit("__p", 1)[0]) == a.side]
    if not a.all_pages:
        pids = [p for p in pids if all((PRED / n / f"{p}.json").exists() for n in a.names)]
    print(f"{len(pids)} {a.side} pages" + ("" if a.all_pages else " predicted by every method"))
    for n in a.names:
        c = collections.Counter(); miss = 0
        for pid in pids:
            key = json.load((D.KEY / f"{pid}.json").open()); f = PRED / n / f"{pid}.json"
            pred = json.load(f.open()) if f.exists() else None
            miss += pred is None
            c += score_page(key, pred)
        print(f"\n{n}" + (f" ({miss} pages scored empty)" if miss else ""))
        print("\n".join(report(c)))
