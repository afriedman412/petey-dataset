"""The manual-only detector trained on dataset build f3b20fb1 (remote/train_build.sh, 2026-11-23), home half: each
seed's boxes (predictions/rfdetr_build_s<seed>_all) cut at the score with the best fields-found F1 on the val side,
then the test side scored once at that cut, against the key by side (runs/benchmark/val, test: the committed key the
build matched page for page). Per seed and the mean.

    venv/bin/python runs/training/build_eval.py [--seeds 1 2]
"""
import argparse, collections, json, statistics

import petey_dataset as D
from petey_dataset.benchmark.score import score_page

PRED = D.BENCHMARK / "predictions"
CUTS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
KEYS = ("found_hit", "found_found", "found_key")


def f1(c):
    p = c["found_hit"] / c["found_found"] if c["found_found"] else 0.0
    r = c["found_hit"] / c["found_key"] if c["found_key"] else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def side_pages(side):
    return [e["page_id"] for e in json.loads((D.BENCHMARK / side / "index.json").read_text())]


def score(name, side, cut):
    tot, miss = collections.Counter(), 0
    for pid in side_pages(side):
        f = PRED / name / f"{pid}.json"
        pred = None
        if f.exists():
            pred = {"fields": [x for x in json.load(f.open())["fields"] if x.get("score", 1) >= cut], "groups": []}
        else:
            miss += 1
        c = score_page(json.loads((D.BENCHMARK / side / f"{pid}.json").read_text()), pred)
        tot += collections.Counter({k: c[k] for k in KEYS})
    return tot, miss


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2])
    ap.add_argument("--names", nargs="*", help="prediction folders instead (each <name>_all), e.g. rfdetr_build_both_s1")
    a = ap.parse_args()
    tests = []
    for s in (a.names or a.seeds):
        name = f"{s}_all" if a.names else f"rfdetr_build_s{s}_all"
        cut = max(CUTS, key=lambda c: f1(score(name, "val", c)[0])[0])
        v, _ = score(name, "val", cut)
        t, miss = score(name, "test", cut)
        F, P, R = f1(t); tests.append(F)
        print(f"{s if a.names else 'seed ' + str(s)}: cut {cut:.2f} (val F1 {f1(v)[0]:.1%})  test F1 {F:.1%}  P {P:.1%}  R {R:.1%}  "
              f"({t['found_key']} key fields" + (f", {miss} pages without predictions" if miss else "") + ")")
    if len(tests) > 1:
        print(f"mean test F1 {statistics.mean(tests):.1%} (seeds differ by {max(tests) - min(tests):.1%})")
