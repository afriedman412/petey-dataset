"""The manual-only k-fold on training set v2 (Andrew, 2026-11-22: "run a k=5 test now with the last gen splits ... get
a look at the CI"), home half. Per fold: the detector's boxes (predictions/rfdetr_kfold_v2_fold<k>_all, from
remote/kfold_v2.sh) cut at the score that gives the best fields-found F1 on the fold's own valid forms' key pages,
then the fold's held-out key pages scored at that cut. Reported per fold, the mean and spread across folds, pooled,
pooled by split-v2 side of the held-out forms, and a 95% interval on the pooled F1 by resampling format groups
(split v2's groups, as the folds were drawn) with replacement.

    venv/bin/python runs/training/kfold_v2_eval.py [--folds 5] [--reps 2000]
"""
import argparse, collections, json, random, statistics
from pathlib import Path

import petey_dataset as D
from petey_dataset.benchmark.score import score_page

T = Path(__file__).parent
PRED = D.BENCHMARK / "predictions"
CUTS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
SPLIT = json.load((D.RUNS / "inventory/formats/v2/split.json").open())
KEYS = ("found_hit", "found_found", "found_key")


def f1(c):
    p = c["found_hit"] / c["found_found"] if c["found_found"] else 0.0
    r = c["found_hit"] / c["found_key"] if c["found_key"] else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def page_counts(k, pids, cut):
    """{pid: Counter} at the cut; a page with no prediction file scores empty."""
    out = {}
    for pid in pids:
        f = PRED / f"rfdetr_kfold_v2_fold{k}_all" / f"{pid}.json"
        pred = None
        if f.exists():
            pred = {"fields": [x for x in json.load(f.open())["fields"] if x.get("score", 1) >= cut], "groups": []}
        c = score_page(json.load((D.KEY / f"{pid}.json").open()), pred)
        out[pid] = collections.Counter({x: c[x] for x in KEYS})
    return out


def total(counts):
    return sum(counts.values(), collections.Counter())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    held = {}; rows = []
    for k in range(a.folds):
        p = json.load((T / "v2" / "kfold_pids" / f"fold{k}.json").open())
        cut = max(CUTS, key=lambda c: f1(total(page_counts(k, p["valid"], c)))[0])
        pc = page_counts(k, p["test"], cut); held.update(pc)
        missing = sum(not (PRED / f"rfdetr_kfold_v2_fold{k}_all" / f"{pid}.json").exists() for pid in p["test"])
        F, P, R = f1(total(pc))
        rows.append(F)
        print(f"fold {k}: cut {cut:.2f}  F1 {F:6.1%}  P {P:6.1%}  R {R:6.1%}  ({len(p['test'])} pages, {total(pc)['found_key']} key fields"
              + (f", {missing} without predictions" if missing else "") + ")")
    print(f"\nacross folds: mean {statistics.mean(rows):.1%}, sd {statistics.stdev(rows):.1%}, range {min(rows):.1%} - {max(rows):.1%}")
    F, P, R = f1(total(held))
    print(f"pooled: F1 {F:.1%}  P {P:.1%}  R {R:.1%}  ({len(held)} pages, {total(held)['found_key']} key fields)")
    by_side = collections.defaultdict(dict)
    for pid, c in held.items():
        by_side[SPLIT["split"].get(pid.rsplit("__p", 1)[0], "none")][pid] = c
    for side in ("train", "val", "test", "none"):
        if by_side.get(side):
            F, P, R = f1(total(by_side[side]))
            print(f"  held-out forms on the {side:5s} side: F1 {F:6.1%}  P {P:6.1%}  R {R:6.1%}  ({len(by_side[side])} pages)")
    groups = collections.defaultdict(collections.Counter)
    for pid, c in held.items():
        form = pid.rsplit("__p", 1)[0]
        groups[SPLIT["group"].get(form, form)] += c
    gl = list(groups.values()); rng = random.Random(7)
    boot = sorted(f1(sum((rng.choice(gl) for _ in gl), collections.Counter()))[0] for _ in range(a.reps))
    lo, hi = boot[int(0.025 * a.reps)], boot[int(0.975 * a.reps) - 1]
    print(f"95% interval on the pooled F1, {len(gl)} format groups resampled {a.reps} times: {lo:.1%} - {hi:.1%}")
