import collections, csv, json
import petey_dataset as D
from petey_dataset.benchmark.score import units
looks = json.load(open("field_looks.json"))
meta = {r["id"]: r for r in csv.DictReader((D.RUNS / "inventory/formats/v2/forms.csv").open())}
rows = [json.loads(l) for l in open("hard_fields.jsonl")]
rows = [r for r in rows if not r["split"]]
umap = {}
for pid in {r["page"] for r in rows}:
    unit, _, _ = units(json.load((D.KEY / f"{pid}.json").open()))
    inv = collections.defaultdict(list)
    for f, u in unit.items(): inv[u].append(f)
    umap[pid] = inv
for r in rows:
    fs = [r["unit"]] if r["kind"] == "choice" else umap[r["page"]][r["unit"]]
    lk = looks[r["page"]]["look"]
    r["look"] = ("box: " if r["kind"] == "choice" else "text: ") + lk.get(fs[0], "?")
    n = looks[r["page"]]["n_fields"]
    r["crowd"] = "under 30 fields" if n < 30 else "30-79" if n < 80 else "80-149" if n < 150 else "150+ fields"
    m = meta.get(r["page"].rsplit("__p", 1)[0], {})
    r["source"] = m.get("fillable") or "?"; r["level"] = m.get("level") or "?"; r["domain"] = m.get("domain") or "?"
s = sorted(rows, key=lambda r: r["difficulty"]); hard = {id(r) for r in s[:len(s)//10]}
M = ["ours (fold)", "ffdnet_l", "gpt", "gemini", "light"]
print(f"{'':36s}{'fields':>7s}{'hard':>6s}{'x avg':>6s}  " + "".join(f"{m[:8]:>8s}" for m in M))
for dim, minn in (("look", 150), ("size", 0), ("crowd", 0), ("source", 0), ("level", 0), ("domain", 1500)):
    print(f"-- {dim}")
    g = collections.defaultdict(list)
    for r in rows: g[r[dim]].append(r)
    for v, rs in sorted(g.items(), key=lambda kv: -sum(id(r) in hard for r in kv[1]) / len(kv[1])):
        if len(rs) < minn: continue
        h = sum(id(r) in hard for r in rs)
        print(f"{v[:36]:36s}{len(rs):7d}{h:6d}{(h/len(rs))/0.1:6.1f}  " + "".join(f"{100*sum(r['hit'][m] for r in rs)/len(rs):8.1f}" for m in M))
json.dump([{k: r[k] for k in ("page", "unit", "difficulty", "look", "size", "crowd", "source", "kind", "hit")} for r in rows], open("hard_fields_traits.json", "w"))
