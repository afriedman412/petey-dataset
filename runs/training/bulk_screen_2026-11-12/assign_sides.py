"""Sides for the validated scraped forms (Andrew, 2026-11-12: "lets give them sides"): the bulk / wild / safe forms he
validated were train by default (export.py); split v2's rule for new forms instead (docs/PLAN_SPLIT_2026-11-10.md step
2, balance part): publishers never straddle, so forms group by their source URL's host (a subdomain joins its parent
when both are present); a host that already has a side in split v2 (an org of a split form) keeps it; the other groups
go, in a seeded shuffle, to the side furthest below its 70 / 15 / 15 share of fields. No copy check (Andrew: "it's
bulk"). Written into runs/inventory/formats/v2/split.json (split + group; backup beside it) with a record of each
assignment, split_additions_2026-11-12.json. Run with the petey-dataset venv.
"""
import csv, json, random, re, shutil
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

from petey_dataset.blueprints import blueprint_paths, working_path, load, widgets
from petey_dataset import verdicts as V

HERE = Path(__file__).parent
RUNS = HERE.parents[1]
INV = RUNS / "inventory/formats/v2"
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 20261112


def host(url: str) -> str:
    h = (urlparse(url or "").hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


if __name__ == "__main__":
    S = json.load(open(INV / "split.json"))
    split, group = S["split"], S["group"]
    P = blueprint_paths()
    forms = {}
    for b in P:
        if not b.startswith(("bulk__", "wild__", "safe__")) or b in split:
            continue
        p = working_path(b, P)
        bp = load(p)
        if not V.structure_ok(V.load_verdicts(b), p, bp):
            continue
        n = sum(1 for s in (bp.get("fields") or {}).values() if isinstance(s, dict) for w in widgets(s) if w.get("rect"))
        forms[b] = {"host": host((bp.get("x_petey_source") or {}).get("url")), "fields": n}
    hosts = sorted({f["host"] for f in forms.values()})
    parent = {h: min((o for o in hosts if h == o or h.endswith("." + o)), key=len) for h in hosts}
    # a host that already has a side: the org (or URL host) of a form in split v2
    known = {}
    for r in csv.DictReader(open(INV / "forms.csv")):
        for h in (r["org"].strip().lower(), host(r["url"])):
            h = h[4:] if h.startswith("www.") else h
            if re.match(r"^[a-z0-9.-]+\.[a-z]{2,}$", h):
                known.setdefault(h, (r["split"], r["format_group"]))
    groups = defaultdict(list)
    for b, f in forms.items():
        groups[parent[f["host"]]].append(b)
    have = Counter()
    for b, s in split.items():
        pass
    tot = Counter()
    rec = {}
    order = sorted(groups); random.Random(SEED).shuffle(order)
    for g in order:
        hit = next((known[k] for k in known if g == k or g.endswith("." + k) or k.endswith("." + g)), None)
        if hit:
            side, how = hit[0], f"publisher {g} already on {hit[0]}"
        else:
            total = sum(tot.values()) or 1
            side = min(TARGET, key=lambda s: (tot[s] / total - TARGET[s], s))
            how = "balance"
        for b in groups[g]:
            split[b] = side; group[b] = f"site:{g}"
            rec[b] = {"side": side, "group": f"site:{g}", "how": how, "fields": forms[b]["fields"]}
            tot[side] += forms[b]["fields"]
    shutil.copy2(INV / "split.json", INV / "split_before_2026-11-12.json")
    json.dump(S, open(INV / "split.json", "w"), indent=0)
    json.dump(rec, open(INV / "split_additions_2026-11-12.json", "w"), indent=1)
    by = Counter(r["side"] for r in rec.values())
    print(f"{len(rec)} validated scraped forms in {len(groups)} site groups: {dict(by)}; fields {dict(tot)}; "
          f"by publisher already on a side: {sum(1 for r in rec.values() if r['how'] != 'balance')}")
    for side in ("val", "test"):
        print(f"  {side}: {sorted({r['group'][5:] for r in rec.values() if r['side'] == side})[:12]}")
