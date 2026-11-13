"""False boxes on the same 1,690 held-out pages: precision per method, where false boxes land, and ours at other cuts."""
import collections, json
import petey_dataset as D
from petey_dataset.benchmark.score import IOU, drop_in_ignored, match, units
PRED = D.BENCHMARK / "predictions"
rows = [json.loads(l) for l in open("hard_fields.jsonl")]
diff = {(r["page"], r["unit"]): r["difficulty"] for r in rows}
fold_of = {r["page"]: r["fold"] for r in rows}
ns = sorted((r for r in rows if not r["split"]), key=lambda r: r["difficulty"])
hard10 = {(r["page"], r["unit"]) for r in ns[:len(ns)//10]}
hard20 = {(r["page"], r["unit"]) for r in ns[:len(ns)//5]}
METHODS = {"ffdnet_l": "ffdnet_l", "gpt": "gpt-6.1-sol", "gemini": "gemini-4-argon", "light": "light", "claude": "claude-opus-5"}

def ur(page):
    unit, vals, kind = units(page)
    rect = {f["id"]: f["rect"] for f in page.get("fields") or []}
    u = {**vals, **{f: r for f, r in rect.items() if kind[f] == "choice"}}
    whole = {x for x, n in collections.Counter(unit[f] for f in kind if kind[f] != "choice").items() if n >= 2}
    return u, whole

def touches(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

keys = {}
for pid in fold_of:
    k = json.load((D.KEY / f"{pid}.json").open()); keys[pid] = (k, *ur(k))

def run(get_pred):
    c = collections.Counter()
    for pid, (k, ku, kw) in keys.items():
        pred = drop_in_ignored(get_pred(pid), k.get("ignored") or [])
        pu, pw = ur(pred)
        m = match(ku, pu, IOU, whole=(kw, pw)); hit = set(m.values())
        c["key"] += len(ku); c["found"] += len(pu); c["tp"] += len(m)
        c["h10"] += sum((pid, u) in hard10 for u in hit); c["h20"] += sum((pid, u) in hard20 for u in hit)
        for f, r in pu.items():
            if f in m: continue
            near = [u for u, kr in ku.items() if touches(r, kr)]
            if not near: c["fp_nothing"] += 1
            elif any(u not in hit for u in near): c["fp_on_missed"] += 1      # a wrong-shaped try at a field it missed
            else: c["fp_on_found"] += 1                                        # extra box over fields already matched
            if near and any((pid, u) in hard10 for u in near): c["fp_on_hard10"] += 1
    return c

def show(lab, c):
    p, r = c["tp"]/c["found"], c["tp"]/c["key"]; fp = c["found"]-c["tp"]
    print(f"{lab:16s} P {100*p:5.1f}  R {100*r:5.1f}  F1 {200*p*r/(p+r):5.1f}  false {fp:6d}  "
          f"(nothing there {c['fp_nothing']:5d} | bad try at a missed field {c['fp_on_missed']:5d} | extra over a found field {c['fp_on_found']:5d})"
          f"  hard10 R {100*c['h10']/len(hard10):5.1f}  hard20 R {100*c['h20']/len(hard20):5.1f}")

load = lambda d: (lambda pid: json.load((PRED / d / f"{pid}.json").open()))
allp = {pid: json.load((PRED / f"rfdetr_fold{f}_all" / f"{pid}.json").open()) for pid, f in fold_of.items()}
show("ours @0.40", run(lambda pid: json.load((PRED / f"rfdetr_fold{fold_of[pid]}" / f"{pid}.json").open())))
for lab, d in METHODS.items():
    show(lab, run(load(d)))
print("-- ours at other cuts (from the scored boxes)")
for cut in (0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05):
    show(f"ours cut {cut}", run(lambda pid: {**allp[pid], "fields": [f for f in allp[pid]["fields"] if f["score"] >= cut]}))
