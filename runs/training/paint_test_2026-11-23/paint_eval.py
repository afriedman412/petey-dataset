"""Painting on / off, home half (paint_render.py says what the arms are): each arm's boxes cut at the score with the
best fields-found F1 on the val side, the test side scored once at that cut (build_eval.py's way), plus recall by the
key's kind at that cut (the key cut down to one kind, every prediction kept: text, choice, printed). Arms whose
predictions are not home yet are skipped.

    venv/bin/python runs/training/paint_test_2026-11-23/paint_eval.py [--seeds 1]
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import petey_dataset as D
from petey_dataset.benchmark.score import score_page
from build_eval import CUTS, KEYS, PRED, f1, score, side_pages

KINDS = ("text", "choice", "printed")


def recall_by_kind(name, side, cut):
    tot = collections.Counter()
    for pid in side_pages(side):
        f = PRED / name / f"{pid}.json"
        pred = {"fields": [x for x in json.load(f.open())["fields"] if x.get("score", 1) >= cut], "groups": []} \
            if f.exists() else None
        key = json.loads((D.BENCHMARK / side / f"{pid}.json").read_text())
        for k in KINDS:
            sub = {**key, "fields": [x for x in key["fields"] if (x.get("kind") or "text") == k]}
            if not sub["fields"]:
                continue
            c = score_page(sub, pred)
            tot[f"{k}_hit"] += c["found_hit"]; tot[f"{k}_key"] += c["found_key"]
    return tot


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="*", type=int, default=[1])
    a = ap.parse_args()
    for s in a.seeds:
        for arm in ("paint_on", "paint_off"):
            name = f"rfdetr_{arm}_s{s}_all"
            if not (PRED / name).exists():
                print(f"{arm} s{s}: not home yet"); continue
            cut = max(CUTS, key=lambda c: f1(score(name, "val", c)[0])[0])
            v, _ = score(name, "val", cut)
            t, miss = score(name, "test", cut)
            F, P, R = f1(t)
            k = recall_by_kind(name, "test", cut)
            kinds = "  ".join(f"{x} R {k[x + '_hit'] / k[x + '_key']:.1%} ({k[x + '_key']})" for x in KINDS if k[x + "_key"])
            print(f"{arm} s{s}: cut {cut:.2f} (val F1 {f1(v)[0]:.1%})  test F1 {F:.1%}  P {P:.1%}  R {R:.1%}  "
                  f"({t['found_key']} key fields" + (f", {miss} pages without predictions" if miss else "") + ")")
            print(f"    recall by kind: {kinds}")
