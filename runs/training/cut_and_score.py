"""Step 6 (home half) of docs/PLAN_TRAINING_RUN_2026-11-09.md: a detector's scored boxes (predictions/<name>_all, every
box down to 0.05, from remote/predict.py or eval/benchmark_ffd.py) scored with the benchmark's own page scorer
(petey_dataset.benchmark.score.score_page), the cut-off chosen on the val side of the split, the test side scored once
at that cut. Fields found only (one class: the S count that matters, 2026-11-04), reported with and without the
CommonForms-seen pages (runs/benchmark/commonforms_seen.json). Writes predictions/<name>/<page id>.json at the chosen
cut for the test pages, so eval/benchmark_score.py and the hybrid can read them.

    venv/bin/python runs/training/cut_and_score.py rfdetr_ours [ffdetr ...] [--cuts 0.2,0.3,...]
        [--fixed ffdnet_l light ...]      prediction folders with no scores (already cut): test side as they are
"""
import argparse, collections, json
from pathlib import Path

import petey_dataset as D
from petey_dataset.benchmark.score import score_page

PRED = D.BENCHMARK / "predictions"
split = json.load((D.RUNS / "inventory/formats/v2/split.json").open())["split"]
seen = set(json.load((D.BENCHMARK / "commonforms_seen.json").open())["pages"])


def pages(side):
    return [e["page_id"] for e in json.load((D.KEY / "index.json").open()) if split.get(e["page_id"].rsplit("__p", 1)[0]) == side]


def f1(c):
    p = c["found_hit"] / c["found_found"] if c["found_found"] else 0.0
    r = c["found_hit"] / c["found_key"] if c["found_key"] else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def merge_types(fields):
    """A box the detector listed under more than one type (same rect, a score each) as one field: the higher type and
    its score, every listed type's score kept in `types` ({kind: score}; a type not listed scored under the 0.05
    floor). 2026-11-14 (Andrew: keep the higher score): 30,157 such boxes in rfdetr_3c_e15_all."""
    by = {}
    for x in fields:
        k = tuple(x["rect"])
        f = by.setdefault(k, {**x, "types": {}})
        kind = x.get("kind", "text")
        f["types"][kind] = max(f["types"].get(kind, 0.0), x.get("score", 1))
        if x.get("score", 1) > f.get("score", 1):
            f.update({"id": x["id"], "kind": kind, "score": x["score"]})
    return list(by.values())


def score(name, side, cut, write=False, without_seen=False, fixed=False):
    tot = collections.Counter(); miss = 0
    for pid in pages(side):
        if without_seen and pid in seen:
            continue
        key = json.load((D.KEY / f"{pid}.json").open())
        f = PRED / (name if fixed else f"{name}_all") / f"{pid}.json"
        if not f.exists():
            miss += 1; pred = None
        elif fixed:
            pred = json.load(f.open())
        else:
            d = json.load(f.open())
            pred = {"fields": [x for x in merge_types(d["fields"]) if x.get("score", 1) >= cut], "groups": []}
            if write:
                (PRED / name).mkdir(exist_ok=True)
                json.dump(pred, (PRED / name / f"{pid}.json").open("w"))
        tot += score_page(key, pred)
    return tot, miss


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--fixed", nargs="*", default=[])
    ap.add_argument("--cuts", default="0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.7")
    a = ap.parse_args()
    cuts = [float(x) for x in a.cuts.split(",")]
    for name in a.names:
        best = max(cuts, key=lambda c: f1(score(name, "val", c)[0])[0])
        v, _ = score(name, "val", best)
        t, miss = score(name, "test", best, write=True)
        tn, _ = score(name, "test", best, without_seen=True)
        print(f"{name}: cut {best} (val F1 {f1(v)[0]:.1%})")
        for lab, c in (("test", t), ("test without CommonForms-seen pages", tn)):
            F, P, R = f1(c)
            print(f"  {lab:38s} fields found F1 {F:6.1%}  P {P:6.1%}  R {R:6.1%}   ({c['found_key']} in the key, {c['found_found']} found)")
            B, BP, BR = f1({"found_hit": c["box_hit"], "found_found": c["box_found"], "found_key": c["box_key"]})
            print(f"  {'':38s} boxes found  F1 {B:6.1%}  P {BP:6.1%}  R {BR:6.1%}   ({c['box_key']} in the key, {c['box_found']} found; groups ignored)")
        if miss:
            print(f"  {miss} test pages without a prediction file (scored empty)")
    for name in a.fixed:
        t, miss = score(name, "test", 0, fixed=True)
        tn, _ = score(name, "test", 0, fixed=True, without_seen=True)
        print(f"{name} (as published):")
        for lab, c in (("test", t), ("test without CommonForms-seen pages", tn)):
            F, P, R = f1(c)
            print(f"  {lab:38s} fields found F1 {F:6.1%}  P {P:6.1%}  R {R:6.1%}   ({c['found_key']} in the key, {c['found_found']} found)")
            B, BP, BR = f1({"found_hit": c["box_hit"], "found_found": c["box_found"], "found_key": c["box_key"]})
            print(f"  {'':38s} boxes found  F1 {B:6.1%}  P {BP:6.1%}  R {BR:6.1%}   ({c['box_key']} in the key, {c['box_found']} found; groups ignored)")
        if miss:
            print(f"  {miss} test pages without a prediction file (scored empty)")
