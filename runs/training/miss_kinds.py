"""Box-level errors on the 430 test pages (runs/benchmark/key_test430), split: key boxes missed with no predicted box
touching them ("missed entirely") vs near misses (a predicted box overlaps, no match); unmatched predicted boxes touching
a key box vs touching nothing. By page source (the scraped forms you validated vs your other forms), and v2 (with bulk)
against the COCO-start model trained on your forms only, box by box. 2026-11-14 (Andrew: "how much of our errors are
fields we miss entirely? I wonder if the bulk fields are the problem").

    venv/bin/python runs/training/miss_kinds.py
"""
import collections, json
import petey_dataset as D
import cut_and_score as C
from petey_dataset.benchmark.score import match, drop_in_ignored

KEY = D.BENCHMARK / "key_test430"; PRED = D.BENCHMARK / "predictions"
ix = json.load((KEY / "index.json").open()); sets = {e["page_id"]: e["set"] for e in ix}

def touch(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

def load(name, pid, cut=None):
    f = PRED / name / f"{pid}.json"
    if not f.exists(): return {"fields": [], "groups": []}
    d = json.load(f.open())
    if cut is not None:
        d = {"fields": [x for x in C.merge_types(d["fields"]) if x.get("score", 1) >= cut]}
    return d

def errors(name, cut=None):
    st = {}   # (pid, key id) -> status
    fp = collections.Counter()
    for pid in sets:
        key = json.load((KEY / f"{pid}.json").open()); pred = drop_in_ignored(load(name, pid, cut), key.get("ignored") or [])
        kr = {f["id"]: f["rect"] for f in key["fields"]}; kk = {f["id"]: f.get("kind", "text") for f in key["fields"]}
        pr = {f["id"]: f["rect"] for f in pred["fields"]}
        m = match(kr, pr, 0.5); hit = set(m.values())
        src = "scraped" if sets[pid] == "scraped" else "yours"
        for k, r in kr.items():
            s = "found" if k in hit else ("near miss" if any(touch(r, q) for q in pr.values()) else "missed entirely")
            st[(pid, k)] = (s, src, kk[k])
        for f, r in pr.items():
            if f not in m:
                fp[(src, "touches a key box" if any(touch(r, q) for q in kr.values()) else "touches nothing")] += 1
    return st, fp

arms = {"ours offline (3c + judge)": ("rfdetr_3c_both_e30_sigl", None), "v2 boxes alone": ("rfdetr_v2_both_all", 0.4),
        "your forms only (COCO start)": ("rfdetr_coco_1120_v2pages_all", 0.4)}
res = {}
for lab, (n, cut) in arms.items():
    st, fp = errors(n, cut); res[lab] = st
    print(f"\n== {lab}")
    for src in ("yours", "scraped", "all"):
        c = collections.Counter(s for s, so, _ in st.values() if src in ("all", so))
        tot = sum(c.values()); miss = c["near miss"] + c["missed entirely"]
        f = collections.Counter({k[1]: v for k, v in fp.items() if src in ("all", k[0])})
        if src == "all":
            f = collections.Counter(); [f.update({k[1]: v}) for k, v in fp.items()]
        print(f"  {src:8s} key boxes {tot:6d}  missed {miss:5d} ({miss/tot:.1%}): entirely {c['missed entirely']:5d}, near {c['near miss']:5d}"
              f"  | extra boxes {sum(f.values()):5d}: touching a key box {f['touches a key box']:5d}, touching nothing {f['touches nothing']:5d}")
    c = collections.Counter(kd for s, so, kd in st.values() if s == "missed entirely")
    print("  missed entirely by type:", dict(c))
a, b = res["v2 boxes alone"], res["your forms only (COCO start)"]
for src in ("yours", "scraped"):
    v2_only_miss = sum(1 for k in a if a[k][1] == src and a[k][0] != "found" and b[k][0] == "found")
    fo_only_miss = sum(1 for k in a if a[k][1] == src and b[k][0] != "found" and a[k][0] == "found")
    both = sum(1 for k in a if a[k][1] == src and b[k][0] != "found" and a[k][0] != "found")
    print(f"{src}: missed by v2 only {v2_only_miss}, by forms-only only {fo_only_miss}, by both {both}")
