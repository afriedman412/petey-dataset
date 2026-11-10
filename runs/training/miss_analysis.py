"""Where a detector's recall goes on the test side: the key units it misses, by kind, by domain (runs/benchmark/
domains.json), by box size, and the boxes it finds that match nothing. The scorer's own matching
(petey_dataset.benchmark.score: units, match), on the test pages every named method predicted, so methods compare.

    venv/bin/python runs/training/miss_analysis.py rfdetr_ours ffdnet_l [light]
"""
import collections, json, sys
from pathlib import Path

import petey_dataset as D
from petey_dataset.benchmark.score import IOU, drop_in_ignored, match, units

PRED = D.BENCHMARK / "predictions"
split = json.load((D.RUNS / "inventory/formats/v2/split.json").open())["split"]
domains = json.load((D.BENCHMARK / "domains.json").open())
test = [e["page_id"] for e in json.load((D.KEY / "index.json").open()) if split.get(e["page_id"].rsplit("__p", 1)[0]) == "test"]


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


def analyse(name, pids):
    miss = collections.defaultdict(collections.Counter); tot = collections.defaultdict(collections.Counter)
    fp = collections.Counter(); nfound = 0
    for pid in pids:
        key = json.load((D.KEY / f"{pid}.json").open())
        pred = drop_in_ignored(json.load((PRED / name / f"{pid}.json").open()), key.get("ignored") or [])
        k_unit, k_vals, k_kind = units(key); p_unit, p_vals, p_kind = units(pred)
        k_rect = {f["id"]: f["rect"] for f in key["fields"]}; p_rect = {f["id"]: f["rect"] for f in pred.get("fields") or []}
        k_units = {**k_vals, **{f: r for f, r in k_rect.items() if k_kind[f] == "choice"}}
        p_units = {**p_vals, **{f: r for f, r in p_rect.items() if p_kind[f] == "choice"}}
        whole = tuple({u for u, n in collections.Counter(un[f] for f in kd if kd[f] != "choice").items() if n >= 2}
                      for un, kd in ((k_unit, k_kind), (p_unit, p_kind)))
        m = match(k_units, p_units, IOU, whole=whole)
        hit = set(m.values())
        form = pid.rsplit("__p", 1)[0]; dom = (domains.get(form) or {}).get("domain") or "untagged"
        kinds_of = collections.defaultdict(set)
        for f, u in k_unit.items():
            kinds_of[u].add(k_kind[f])
        for u, r in k_units.items():
            kind = "choice" if u not in k_vals else ("printed" if kinds_of[u] == {"printed"} else "text")
            parts = "split value" if u in whole[0] else "single"
            for dim, val in (("kind", kind), ("domain", dom), ("size", size_bucket(r)), ("parts", parts)):
                tot[dim][val] += 1
                if u not in hit:
                    miss[dim][val] += 1
        nfound += len(p_units); fp.update(size_bucket(p_units[f]) for f in p_units if f not in m)
    return miss, tot, fp, nfound


if __name__ == "__main__":
    names = sys.argv[1:]
    pids = [p for p in test if all((PRED / n / f"{p}.json").exists() for n in names)]
    print(f"{len(pids)} test pages predicted by every method")
    res = {n: analyse(n, pids) for n in names}
    for dim in ("kind", "parts", "size", "domain"):
        rows = sorted(res[names[0]][1][dim].items(), key=lambda kv: -kv[1])
        print(f"\nrecall by {dim}" + "".join(f"{n:>14s}" for n in names) + "    (key units)")
        for val, n_key in rows:
            if n_key < 100 and dim == "domain":
                continue
            print(f"  {val:28s}" + "".join(f"{1 - res[n][0][dim][val] / n_key:13.1%} " for n in names) + f"   {n_key}")
    print("\nfalse positives (found boxes matching nothing), by size:")
    for n in names:
        fp, nf = res[n][2], res[n][3]
        print(f"  {n}: {sum(fp.values())} of {nf} found; " + ", ".join(f"{k} {v}" for k, v in fp.most_common()))
