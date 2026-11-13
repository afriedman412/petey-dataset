"""The scraped pages for training set v2 (Andrew, 2026-11-12: "go for it with the full (bulk + validated) data set"):
v1's scraped rows (publisher labels, FFDNet ignore areas painted on the box's images) minus

    the same-publisher forms   publisher_drop.json (a publisher with a val / test form: 33 forms)
    validated scraped forms    a scraped form Andrew validated under its own section (bulk__ / wild__ / safe__) comes
                               in through the ours export with his labels; its publisher-label copy goes
    val / test sites           a site whose validated scraped forms went to val or test (assign_sides.py,
                               split_additions_2026-11-12.json): its other scraped forms leave training too, so a
                               publisher never straddles (subdomains count as the site)

Writes v2/labels/wild.jsonl (rows unchanged, images still under images/wild: on the box, v2/images/wild links to v1's).

    python3 runs/training/bulk_screen_2026-11-12/wild_v2.py
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
T = HERE.parent

if __name__ == "__main__":
    pub = set(json.load(open(HERE / "publisher_drop.json"))["drop"])
    add = json.load(open(T.parents[0] / "inventory/formats/v2/split_additions_2026-11-12.json"))
    held = {r["group"][5:] for r in add.values() if r["side"] in ("val", "test")}
    def site_held(site):
        s = (site or "").lower(); s = s[4:] if s.startswith("www.") else s
        return any(s == h or s.endswith("." + h) or h.endswith("." + s) for h in held if s)
    ours = [json.loads(l) for l in open(T / "v2/labels/ours.jsonl")]
    validated = {r["form"].split("__", 1)[1] for r in ours if r["form"].startswith(("bulk__", "wild__", "safe__"))}
    kept, why = [], Counter()
    for l in open(T / "v1/labels/wild.jsonl"):
        r = json.loads(l)
        stem = r["form"].split("__", 1)[1]
        if r["form"] in pub:
            why["same publisher as a val / test form"] += 1
        elif stem in validated:
            why["validated: Andrew's labels instead"] += 1
        elif site_held(r.get("site")):
            why["site now on val / test"] += 1
        else:
            kept.append(l)
    (T / "v2/labels").mkdir(parents=True, exist_ok=True)
    (T / "v2/labels/wild.jsonl").write_text("".join(kept))
    print(f"scraped pages kept {len(kept)}; dropped {dict(why)}; validated scraped forms in ours: {len(validated)}")
