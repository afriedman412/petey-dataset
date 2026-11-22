"""Update the key by side, start to finish (petey/docs/PLAN_ONE_SPLIT_2026-11-18.md; the rules: docs/DATASET_RULES.md).
The update-key skill runs this; the key-inventory skill runs it with --preview.

    1. the side file (petey_dataset.split): seeded from split v2 the first time
    2. the leakage tool's page cache and SSCD vectors, refreshed for new or changed pages (scripts/leakage.py pages,
       then embed with the torch venv, ~/.venvs/commonforms)
    3. every form's title, author and publisher (petey_dataset.publisher.record): forms not read yet are read now
       (Haiku, one call a form), into runs/hand_review/form_about.json. Then sides for structure-checked forms that
       have none, by rule and automatically (Andrew, 2026-11-22: "I'm trusting
       you for sides!"): a copy takes its original's side, else its publisher's, else balance. Written to the side file
    4. the publisher rule (no publisher on two sides, petey_dataset.publisher), then the leakage check on the sides
       (scripts/leakage.py check). A failure of either stops here, before the build, and lists the publishers or the
       flagged pages
    5. the key by side (petey_dataset.benchmark.sides) into runs/benchmark/train, val and test, page PDFs included
    6. what changed against the last build, per side; publishers with forms on two sides and forms with no known
       publisher (reported; settling them is Andrew's call); the bulk forms whose publisher has a val or test form,
       left out of training (runs/benchmark/bulk_excluded.json, which the training export reads); what waits outside; saved to
       runs/benchmark/builds/<date>.json

--preview does 1-3 and 5 in memory and a temporary folder (the caches of step 2 are refreshed; they are not the
dataset), skips the leakage check and writes nothing else: the side file, the side folders and the record stay as
they are. Forms read in step 3 are saved either way, as the caches are.

    PYTHONPATH=. venv/bin/python scripts/update_key.py [--preview] [--json]
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

import petey_dataset as D  # noqa: E402
from petey_dataset import leakage as LK  # noqa: E402
from petey_dataset import publisher as PUB  # noqa: E402
from petey_dataset import split as SP  # noqa: E402
from petey_dataset.benchmark import sides as SD  # noqa: E402

LEAK = ROOT / "scripts" / "leakage.py"
CACHE = D.RUNS / "leakage" / "cache"
TORCH_PY = Path.home() / ".venvs" / "commonforms" / "bin" / "python"
BUILDS = D.BENCHMARK / "builds"


def leakage(step: str, split_path: Path, python: str = sys.executable) -> int:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([python, str(LEAK), step, "--split", str(split_path)], cwd=ROOT, env=env).returncode


# ---- sides for new forms ----

def cached_pages() -> tuple[dict, dict]:
    """The leakage cache: {page id: record}, {page id: SSCD vectors} (current images only)."""
    f = CACHE / "pages.json"
    pages = json.loads(f.read_text()) if f.exists() else {}
    vec_of = {}
    z = CACHE / "sscd.npz"
    if z.exists():
        z = np.load(z, allow_pickle=False)
        vecs = z["vecs"]                      # read once: each z[...] reads the whole array from the file again
        for i, (pid, st) in enumerate(zip(z["ids"], z["stamps"])):
            pid = str(pid)
            if pid in pages and pages[pid]["img_stamp"] == int(st):
                vec_of[pid] = vecs[i]
    return pages, vec_of


def find_copies(new: set, known: dict, pages: dict, vec_of: dict) -> tuple[dict, set, list]:
    """For the new forms: {form: (form with a side it copies, score, why)}, the pairs of new forms that copy each
    other, and the new forms the cache holds no page of (no copy check)."""
    query = [p for p, r in pages.items() if r["form"] in new]
    copies, pairs = {}, set()
    for h in LK.copies(query, pages, vec_of):
        f, o = h["form"], h["other_form"]
        if o in new:
            pairs.add(tuple(sorted((f, o))))
        elif o in known and f not in copies:
            copies[f] = (o, h["score"], f"{h['measure']} {h['score']:.2f}: {h['page']} ~ {h['other']}")
    return copies, pairs, sorted(new - {pages[p]["form"] for p in query})


# ---- what changed ----

def shape(page: dict) -> tuple:
    rect = {f["id"]: tuple(f["rect"]) for f in page["fields"]}
    fields = sorted((rect[f["id"]], f["kind"]) for f in page["fields"])
    groups = sorted(sorted(rect[i] for i in g if i in rect) for g in page.get("groups", []))
    return fields, groups, sorted(tuple(r) for r in page.get("ignored", []))


def totals(pages: dict[str, dict]) -> dict:
    t = collections.Counter({"forms": len({p["form"] for p in pages.values()}), "pages with fields": 0,
                             "empty pages": 0, "fields": 0, "option groups": 0, "split values": 0, "printed": 0})
    for p in pages.values():
        kind = {f["id"]: f["kind"] for f in p["fields"]}
        t["pages with fields" if p["fields"] else "empty pages"] += 1
        t["fields"] += len(p["fields"])
        t["printed"] += sum(k == "printed" for k in kind.values())
        for g in p.get("groups", []):
            t["split values" if all(kind.get(i) != "choice" for i in g) else "option groups"] += 1
    return dict(t)


def compare(before: dict[str, dict], after: dict[str, dict]) -> dict:
    """One side's pages before and after a build."""
    fb, fa = {p["form"] for p in before.values()}, {p["form"] for p in after.values()}
    changed = sorted(p for p in set(before) & set(after) if shape(before[p]) != shape(after[p]))
    tb, ta = totals(before), totals(after)
    return {"before": tb, "after": ta,
            "forms in": sorted(fa - fb), "forms out": sorted(fb - fa),
            "pages in": sorted(set(after) - set(before) - {p for p in after if after[p]["form"] in fa - fb}),
            "pages out": sorted(set(before) - set(after)),
            "pages changed": {p: [len(before[p]["fields"]), len(after[p]["fields"])] for p in changed}}


def outside(paths: dict, checked: dict) -> dict:
    """The forms not in the key and why: a structure check gone stale, reviewed with no structure check (validated
    by name or partly reviewed), ignored."""
    from petey_dataset import ignored_forms
    ign = ignored_forms.load()
    c = collections.Counter({"forms ignored": len([b for b in ign if b in paths])})
    for bid in paths:
        if bid in checked or bid in ign or bid.split("__", 1)[0] == "old":
            continue
        v = D.load_verdicts(bid)
        if v.get("structure"):
            c["structure check out of date"] += 1
        elif v.get("verdicts"):
            c["reviewed, no structure check"] += 1
    return dict(c)


def assignment_lines(rep: dict) -> list[str]:
    L = []
    a = rep["assigned"]
    L.append(f"sides for new forms: {len(a)}" + (" (" + ", ".join(f"{s} {n}" for s, n in sorted(
        collections.Counter(r['side'] for r in a.values()).items())) + ")" if a else ""))
    by_how = collections.Counter(r["how"].split(" ", 1)[0] if not r["how"].startswith("copies") else "copy"
                                 for r in a.values())
    if a:
        L.append("  how: " + ", ".join(f"{k} {n}" for k, n in sorted(by_how.items())))
        for f, r in a.items():
            if r["how"] != "balance":
                L.append(f"  {f} -> {r['side']}: {r['how']}")
    if rep["no copy check"]:
        L.append(f"  no copy check (no cached page): {', '.join(rep['no copy check'][:10])}")
    return L


def publisher_lines(rep: dict, top: int = 15) -> list[str]:
    pub = rep.get("publishers") or {}
    st, unk = pub.get("straddles") or [], pub.get("unknown") or []
    L = [f"publishers on more than one side: {len(st)}; forms with no known publisher: {len(unk)}; names merged "
         f"(spelling variants, divisions): {len(pub.get('merged') or {})}"]
    for x in st[:top]:
        L.append(f"  {x['publisher']}: " + ", ".join(f"{s} {len(fs)}" for s, fs in x["sides"].items()))
    if len(st) > top:
        L.append(f"  ... and {len(st) - top} more (the build record lists them all)")
    b = rep.get("bulk excluded")
    if b:
        L.append(f"bulk forms left out of training (publisher on val or test): {b['forms']} of {b['of']['forms']} forms, "
                 f"{b['pages']} pages, {b['fields']} fields")
    return L


def report_lines(rep: dict) -> list[str]:
    L = assignment_lines(rep)
    if rep.get("split"):
        L.insert(0, f"split version {rep['split']['version']} ({rep['split']['made']}: {rep['split']['why']})")
    if rep.get("leakage") is not None:
        L.append(f"leakage check: {'PASS' if rep['leakage'] == 0 else 'FAIL'} ({rep.get('leakage report', '')})")
    for side in SD.SIDES:
        c = rep["sides"][side]
        b, t = c["before"], c["after"]
        L.append(f"{side}: forms {b['forms']} -> {t['forms']}, pages with fields {b['pages with fields']} -> "
                 f"{t['pages with fields']}, empty pages {b['empty pages']} -> {t['empty pages']}, fields {b['fields']}"
                 f" -> {t['fields']} (option groups {t['option groups']}, split values {t['split values']}, printed "
                 f"{t['printed']}); two-page key today: {rep['two-page key'].get(side, 0)} pages")
        L.append(f"  forms in {len(c['forms in'])}, forms out {len(c['forms out'])}, pages in on forms already in "
                 f"{len(c['pages in'])}, pages out {len(c['pages out'])}, pages changed {len(c['pages changed'])}")
    L += publisher_lines(rep)
    if rep["build"]["left out"]:
        L.append(f"left out of the build: {rep['build']['left out']}")
    if rep["build"]["notes"]:
        L.append(f"notes: {rep['build']['notes']}")
    L.append(f"outside the key: {rep['outside']}")
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preview", action="store_true", help="assign and build in memory / a temporary folder only")
    ap.add_argument("--json", action="store_true", help="also print the whole report as JSON")
    a = ap.parse_args(argv)
    today = datetime.date.today().isoformat()
    tmp = Path(tempfile.mkdtemp(prefix="update_key_"))
    try:
        # 1. the side file
        known = SP.load() if SP.FILE.exists() else SP.seed_from_v2()
        if not SP.FILE.exists() and not a.preview:
            SP.write(known)
            print(f"side file seeded from split v2: {len(known)} forms -> {SP.FILE}")
        split_path = SP.FILE if SP.FILE.exists() else tmp / "split.json"
        if not SP.FILE.exists():
            SP.write(known, split_path)
        # 2. the leakage cache
        print("refreshing the leakage page cache ...", flush=True)
        if leakage("pages", split_path):
            print("the leakage page cache failed")
            return 1
        if leakage("embed", split_path, str(TORCH_PY) if TORCH_PY.exists() else sys.executable):
            print("the SSCD vectors failed")
            return 1
        # 3. sides for new forms
        paths = D.blueprint_paths()
        checked = SD.structure_checked(paths)
        new = set(checked) - set(known)
        # dataset bookkeeping, not for production: a Haiku call a new form (petey/docs/TODO.md, 2026-11-22)
        PUB.record(sorted(set(checked) | set(known)), paths=paths)
        pages, vec_of = cached_pages()
        copies, pairs, uncached = find_copies(new, known, pages, vec_of)
        rec = PUB.about()
        publisher_of = {f: a["publisher"] for f, a in rec.items() if a.get("publisher")}
        print(f"encoding {len(checked)} structure-checked forms ...", flush=True)
        enc = SD.encode(checked)
        fields = {b: sum(len(k["fields"]) for k in e["keys"].values()) for b, e in enc.items()}
        assigned = SP.assign(sorted(new), known, copies=copies, new_pairs=pairs, publisher_of=publisher_of,
                             fields=fields, today=today)
        if a.preview:
            SP.write({**known, **assigned}, tmp / "split_preview.json", SP.meta(split_path))
        elif assigned:
            SP.add(assigned)
        side_of = {f: r["side"] for f, r in {**known, **assigned}.items()}
        rep = {"date": today, "preview": a.preview, "assigned": assigned, "no copy check": uncached, "leakage": None}
        rep["split"] = SP.meta(split_path)
        rep["publishers"] = {"straddles": PUB.straddles(rec, side_of),
                             "unknown": sorted(f for f in side_of if f in rec and not rec[f]["publisher"]),
                             "merged": PUB.merge_variants({**rec, **PUB.bulk()})}
        excl = PUB.bulk_excluded(rec, PUB.bulk(), side_of)
        rep["bulk excluded"] = excl["counts"] | {"of": excl["pool"]}
        if not a.preview:
            PUB.BULK_EXCLUDED.write_text(json.dumps(excl, indent=0) + "\n")
        # 4. the publisher rule (forms of one publisher never straddle), then the leakage check; either stops the build
        if not a.preview and rep["publishers"]["straddles"]:
            print("\n".join(assignment_lines(rep) + publisher_lines(rep, top=50)))
            print("STOPPED: publishers with forms on more than one side (above). Settling them moves forms, so it is "
                  "Andrew's call (a re-split, petey_dataset.split.resplit). Nothing was built.")
            return 1
        if not a.preview:
            rep["leakage"] = leakage("check", SP.FILE)
            rep["leakage report"] = str(D.RUNS / "leakage" / f"{SP.FILE.parent.name}_{SP.FILE.stem}_{today}" / "report.md")
            if rep["leakage"]:
                print("\n".join(assignment_lines(rep)))
                print(f"STOPPED: the leakage check failed; the flagged pages are in {rep['leakage report']}. "
                      f"Nothing was built.")
                return 1
        # 5. the build
        before = {s: SD.load_side(D.BENCHMARK / s) for s in SD.SIDES}
        out = tmp / "key" if a.preview else D.BENCHMARK
        print(f"building the key by side -> {out if not a.preview else 'a temporary folder'} ...", flush=True)
        rep["build"] = SD.build(enc, side_of, out, pdfs=not a.preview)
        after = {s: SD.load_side(out / s) for s in SD.SIDES}
        # 6. what changed
        rep["sides"] = {s: compare(before[s], after[s]) for s in SD.SIDES}
        old = json.loads((D.KEY / "index.json").read_text()) if (D.KEY / "index.json").exists() else []
        rep["two-page key"] = dict(collections.Counter(side_of.get(x["page_id"].rsplit("__p", 1)[0], "no side")
                                                       for x in old))
        rep["outside"] = outside(paths, checked)
        print("\n".join(report_lines(rep)))
        if not a.preview:
            BUILDS.mkdir(parents=True, exist_ok=True)
            (BUILDS / f"{today}.json").write_text(json.dumps(rep, indent=1))
        if a.json:
            print(json.dumps(rep, indent=1))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
