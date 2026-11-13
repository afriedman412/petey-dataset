"""For missed text fields, what the method put there: a box around the field (field mostly inside it) but too big for
the scorer, a partial / other overlap, or nothing."""
import collections, json
import petey_dataset as D
from petey_dataset.benchmark.score import units, drop_in_ignored
PRED = D.BENCHMARK / "predictions"
rows = json.load(open("hard_fields_traits.json"))
fold = {json.loads(l)["page"]: json.loads(l)["fold"] for l in open("hard_fields.jsonl")}
M = {"ours (fold)": None, "ffdnet_l": "ffdnet_l", "gpt": "gpt-6.1-sol", "gemini": "gemini-4-argon", "light": "light"}
area = lambda r: max(0, r[2]-r[0]) * max(0, r[3]-r[1])
inter = lambda a, b: area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
keyc, predc = {}, {}
def key_rect(pid, u):
    if pid not in keyc:
        k = json.load((D.KEY / f"{pid}.json").open()); _, vals, _ = units(k)
        keyc[pid] = (k, {**vals, **{f["id"]: f["rect"] for f in k["fields"]}})
    return keyc[pid][1][u]
def preds(pid, m):
    if (pid, m) not in predc:
        d = M[m] or f"rfdetr_fold{fold[pid]}"
        p = drop_in_ignored(json.load((PRED / d / f"{pid}.json").open()), keyc[pid][0].get("ignored") or [])
        predc[(pid, m)] = [f["rect"] for f in p.get("fields") or []]
    return predc[(pid, m)]
looks = ["text: inside a large box", "text: nothing printed", "text: table cell", "text: box", "text: underline"]
for look in looks:
    rs = [r for r in rows if r["look"] == look]
    print(f"\n{look} ({len(rs)} fields): of the fields each method MISSED, what it put there")
    for m in M:
        c = collections.Counter(); ratios = []
        for r in rs:
            if r["hit"][m]: continue
            kr = key_rect(r["page"], r["unit"])
            best = None
            for pr in preds(r["page"], m):
                i = inter(kr, pr)
                if i <= 0: continue
                if i >= 0.8 * area(kr) and area(pr) > area(kr):
                    best = "around it, too big"; ratios.append(area(pr) / max(area(kr), 1e-6)); break
                best = best or "partial overlap"
            c[best or "nothing"] += 1
        n = sum(c.values())
        med = sorted(ratios)[len(ratios)//2] if ratios else 0
        print(f"  {m:12s} missed {n:5d}: around it, too big {c['around it, too big']:5d} (median {med:4.1f}x the field's area) | partial {c['partial overlap']:5d} | nothing {c['nothing']:5d}")

print("\n-- of the 'around it, too big' boxes: one field's cell, or spanning several key fields?")
for look in ("text: inside a large box", "text: table cell", "text: box", "text: underline"):
    rs = [r for r in rows if r["look"] == look]
    for m in ("ours (fold)", "gpt", "gemini"):
        one = many = 0
        for r in rs:
            if r["hit"][m]: continue
            kr = key_rect(r["page"], r["unit"])
            for pr in preds(r["page"], m):
                if inter(kr, pr) >= 0.8 * area(kr) and area(pr) > area(kr):
                    others = sum(1 for u, q in keyc[r["page"]][1].items() if q is not kr and q != kr and inter(q, pr) >= 0.5 * area(q))
                    if others: many += 1
                    else: one += 1
                    break
        print(f"  {look:26s} {m:12s} just this field's space {one:5d} | covers other key fields too {many:5d}")
