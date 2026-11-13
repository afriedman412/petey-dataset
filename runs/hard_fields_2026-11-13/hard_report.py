import json, collections, sys
rows = [json.loads(l) for l in open("hard_fields.jsonl")]
M = list(rows[0]["hit"])
def line(lab, rs):
    n = len(rs)
    return f"{lab:34s}{n:7d}  " + "".join(f"{100*sum(r['hit'][m] for r in rs)/n:8.1f}" if n else "       -" for m in M)
print(f"{'recall (% of key fields found)':34s}{'fields':>7s}  " + "".join(f"{m[:8]:>8s}" for m in M))
print(line("all", rows))
print("-- by how sure FFDetr + FFDNet-S were (mean of best score)")
bands = [(0.8, 1.01, "0.8+  (easy)"), (0.5, 0.8, "0.5-0.8"), (0.3, 0.5, "0.3-0.5"), (0.1, 0.3, "0.1-0.3"), (0.0, 0.1, "under 0.1 (neither saw it)")]
for lo, hi, lab in bands:
    print(line(lab, [r for r in rows if lo <= r["difficulty"] < hi]))
print("-- hardest share by that score")
s = sorted(rows, key=lambda r: r["difficulty"])
for q in (0.05, 0.10, 0.20, 0.50):
    print(line(f"hardest {int(q*100)}%", s[:int(len(s)*q)]))
print(line("easiest 50%", s[len(s)//2:]))
print("-- what the hardest 10% are")
h = s[:len(s)//10]
for dim in ("kind", "size"):
    c = collections.Counter(r[dim] for r in h); call = collections.Counter(r[dim] for r in rows)
    print(dim, ", ".join(f"{k} {v} ({100*v/call[k]:.0f}% of all {k})" for k, v in c.most_common()))
print("split values", sum(r["split"] for r in h))
print("-- by look (all fields)")
for dim in ("kind", "size"):
    for v in sorted({r[dim] for r in rows}):
        print(line(f"{dim}: {v}", [r for r in rows if r[dim] == v]))
print(line("split value", [r for r in rows if r["split"]]))
print("-- missed by both FFDNet-L and light (another outside view)")
print(line("ffdnet_l and light both miss", [r for r in rows if not r["hit"]["ffdnet_l"] and not r["hit"]["light"]]))
print(line("gpt and gemini both miss", [r for r in rows if not r["hit"]["gpt"] and not r["hit"]["gemini"]]))
