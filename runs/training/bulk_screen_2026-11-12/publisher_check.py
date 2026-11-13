"""Bulk forms for training, leakage step 1 of 2 (Andrew, 2026-11-12: "run the publisher check"): split v2 keeps every
publisher on one side, so a scraped form from a publisher that has a val or test form would carry that publisher's
house style into training. Every val / test form's org (runs/inventory/formats/v2/forms.csv, filled for all 1,084)
against every scraped page's site (runs/training/v1/labels/wild.jsonl): the same domain, or one inside the other
(apps.irs.gov ~ irs.gov), drops the whole scraped form. Also the 200 forms of the bulk review section.

    python3 runs/training/bulk_screen_2026-11-12/publisher_check.py   -> publisher_drop.json, publisher_report.txt
"""
import csv, json, re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
RUNS = HERE.parents[1]
DOMAIN = re.compile(r"^[a-z0-9.-]+\.[a-z]{2,}$")


def norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"^https?://", "", s).split("/")[0]
    return s[4:] if s.startswith("www.") else s


def same(a: str, b: str) -> bool:
    return a == b or a.endswith("." + b) or b.endswith("." + a)


if __name__ == "__main__":
    rows = list(csv.DictReader(open(RUNS / "inventory/formats/v2/forms.csv")))
    held = defaultdict(list)                      # org -> val / test forms
    odd = []
    for r in rows:
        if r["split"] in ("val", "test"):
            o = norm(r["org"])
            (held[o] if DOMAIN.match(o) else odd).append(r["id"]) if DOMAIN.match(o) else odd.append((r["id"], r["org"]))
    for r in rows:                                # orgs that are not domains: fall back to the form's URL host
        pass
    url_hosts = {norm(r["url"]) for r in rows if r["split"] in ("val", "test") and r["url"].strip()}
    orgs = set(held) | {h for h in url_hosts if DOMAIN.match(h)}
    wild = [json.loads(l) for l in open(RUNS / "training/v1/labels/wild.jsonl")]
    site_of = {}
    for w in wild:
        site_of.setdefault(w["form"], norm(w.get("site") or ""))
    pages = Counter(w["form"] for w in wild)
    by_site = defaultdict(set)
    for f, s in site_of.items():
        by_site[s].add(f)
    hit_sites = {s: [o for o in orgs if same(s, o)] for s in by_site}
    hit_sites = {s: o for s, o in hit_sites.items() if o}
    drop = sorted(f for s in hit_sites for f in by_site[s])
    json.dump({"drop": drop, "sites": {s: o for s, o in hit_sites.items()}}, open(HERE / "publisher_drop.json", "w"), indent=1)
    out = [f"val + test forms {sum(1 for r in rows if r['split'] in ('val', 'test'))}: {len(orgs)} publishers (org domains + URL hosts); "
           f"orgs that are not a domain: {len(odd)}",
           f"scraped pool: {len(site_of)} forms, {len(wild)} pages, {len(by_site)} sites",
           f"same publisher as a val / test form: {len(hit_sites)} sites, {len(drop)} forms, {sum(pages[f] for f in drop)} pages "
           f"({sum(pages[f] for f in drop) / len(wild):.1%} of pages)",
           f"left: {len(site_of) - len(drop)} forms, {len(wild) - sum(pages[f] for f in drop)} pages",
           "largest sites dropped (forms):"]
    for s in sorted(hit_sites, key=lambda s: -len(by_site[s]))[:20]:
        out.append(f"  {s:40} {len(by_site[s]):4}   matches {', '.join(hit_sites[s][:3])}")
    if odd:
        out.append("orgs that are not a domain (checked by URL host only): " + ", ".join(f"{i} ({o})" for i, o in odd[:10]))
    (HERE / "publisher_report.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
