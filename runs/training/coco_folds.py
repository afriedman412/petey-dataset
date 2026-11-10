"""Five folds over every local form (train, val and test sides of split v2 together) for the detector's k-fold
(Andrew, 2026-11-10: variance across folds, and no format group ever straddles a fold, so a held-out form has no
same-publisher / same-template sibling in training). Folds balance the box count; forms the inventory never saw are a
group of their own. Per fold k: train = the other folds' pages less a tenth of their forms (by group) kept as valid
for the checkpoint pick; the held-out fold's key pages are what gets scored. Writes v1/coco/fold<k>/{train,valid}
(symlinked images, COCO) and v1/folds.json {k: {"forms": [...], "test_pids": [...]}}.

    venv/bin/python runs/training/coco_folds.py [--folds 5] [--seed 7]
"""
import argparse, collections, json, random
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
import coco as C

OUT = C.OUT
INV = OUT.parents[1] / "inventory" / "formats" / "v2"
KEY = OUT.parents[1] / "benchmark" / "key"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rows = C.rows("ours")
    group = json.load((INV / "split.json").open())["group"]
    by_form = collections.defaultdict(list)
    for r in rows:
        by_form[r["form"]].append(r)
    groups = collections.defaultdict(list)
    for f in by_form:
        groups[group.get(f, f)].append(f)
    weight = {g: sum(len(r["boxes"]) for f in fs for r in by_form[f]) for g, fs in groups.items()}
    rng = random.Random(a.seed)
    order = sorted(groups, key=lambda g: -weight[g])
    fold_of, load = {}, [0] * a.folds
    for g in order:                       # greedy: heaviest groups first, into the lightest fold, ties broken at random
        k = min(range(a.folds), key=lambda i: (load[i], rng.random()))
        load[k] += weight[g]
        for f in groups[g]:
            fold_of[f] = k
    key_pids = collections.defaultdict(list)
    for e in json.load((KEY / "index.json").open()):
        key_pids[e["page_id"].rsplit("__p", 1)[0]].append(e["page_id"])
    folds = {}
    for k in range(a.folds):
        held = sorted(f for f, i in fold_of.items() if i == k)
        others = sorted(f for f, i in fold_of.items() if i != k)
        other_groups = sorted({group.get(f, f) for f in others}); rng.shuffle(other_groups)
        valid_groups = set(other_groups[:max(1, len(other_groups) // 10)])
        valid_forms = {f for f in others if group.get(f, f) in valid_groups}
        train = [r for f in others if f not in valid_forms for r in by_form[f]]
        valid = [r for f in valid_forms for r in by_form[f]]
        d = OUT / "coco" / f"fold{k}"
        ti = C.write(d / "train", train); vi = C.write(d / "valid", valid)
        if not (d / "test").exists():
            import os; os.symlink("valid", d / "test")
        folds[k] = {"forms": held, "test_pids": sorted(p for f in held for p in key_pids.get(f, [])),
                    "train_images": ti[0], "train_boxes": ti[1], "valid_images": vi[0], "held_boxes": load[k]}
        print(f"fold {k}: held out {len(held)} forms, {len(folds[k]['test_pids'])} key pages, {load[k]} boxes | train {ti[0]} images {ti[1]} boxes, valid {vi[0]} images")
    json.dump(folds, (OUT / "folds.json").open("w"))
