"""Painting on / off, the short matched test (Andrew, 2026-11-23: "I would like to avoid painting ... ambiguity in the
training data is normal, painting is adding to the problem"; test it "in a way that doesn't involve the 17-hour
training run"). Runs on the box, in a clean checkout of the build's commit (PETEY_DATASET=/data/ds at 89386fa0), over
a copy of build 89386fa0 (/data/pt/build). Both arms: every manual train page + the same sample of bulk forms (whole
forms, by seed, until SAMPLE trainable bulk pages); valid = the val side. The only difference is the bulk image:

    paint_on   the build's own images (FFDNet-L's uncovered boxes painted white)
    paint_off  the same pages rendered again by the same code with no paint areas, into images_off/

The unpainted rows must match the build's rows box for box (only the painting may differ); any mismatch stops it.

    PYTHONPATH=/data/ds PETEY_DATASET=/data/ds ~/venv_build/bin/python paint_render.py /data/pt/build [--sample 8000]
"""
import argparse, collections, json, os, random, sys
from multiprocessing import Pool
from pathlib import Path

import petey_dataset as D
from petey_dataset import build as B, bulk as BK, ignored_forms, pdfs as P
from petey_dataset.benchmark import sides as SD

SEED = 0

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("build"); ap.add_argument("--sample", type=int, default=8000); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    build = Path(a.build)
    rows = [json.loads(l) for l in (build / "labels" / "bulk.jsonl").open()]
    ours = [json.loads(l) for l in (build / "labels" / "ours.jsonl").open()]
    by_form = collections.defaultdict(list)
    for r in rows:
        by_form[r["form"]].append(r)
    forms = sorted(by_form)
    random.Random(SEED).shuffle(forms)
    pick, n = [], 0
    for f in forms:
        if n >= a.sample:
            break
        pick.append(f)
        n += sum(B.trainable(r) for r in by_form[f])
    pick = set(pick)
    print(f"sample: {len(pick)} bulk forms, {n} trainable pages "
          f"({sum(bool(r['ignore']) for f in pick for r in by_form[f])} pages painted)", flush=True)

    # the same jobs as build.build_bulk, for the sampled forms, with no paint areas
    manual = SD.structure_checked(D.blueprint_paths())
    excluded = set(json.loads(BK.EXCLUDED.read_text())["forms"])
    todo, _ = BK.pages(set(manual), set(ignored_forms.load()), excluded)
    sigs = BK.signature_boxes()
    per_form = collections.defaultdict(list)
    for p in todo:
        if p["form"] in pick:
            per_form[p["form"]].append(p)
    assert set(per_form) == pick, f"{len(pick - set(per_form))} sampled forms not in the build's page list"
    off = build / "images_off"
    off.mkdir(exist_ok=True)
    jobs = []
    for form, ps in sorted(per_form.items()):
        p0 = ps[0]
        pids = [f"{form}__p{p['page']}" for p in ps]
        jobs.append((form, str(P.AREAS[p0["area"]][0] / p0["file"]), sorted((p["page"], p["negative"]) for p in ps),
                     {}, {i: sigs[i] for i in pids if i in sigs}, str(off), B.SCALE, B.JPEG_Q,
                     {"area": p0["area"], "site": p0["site"], "sector": p0["sector"]}))
    new, errors = [], []
    with Pool(a.workers) as pool:
        for i, (rs, err) in enumerate(pool.imap_unordered(BK.build_form, jobs, chunksize=4), 1):
            new += rs
            if err:
                errors.append(err)
            if i % 500 == 0:
                print(f"  {i} / {len(jobs)} forms", flush=True)
    if errors:
        sys.exit(f"render errors: {errors[:5]}")

    # the unpainted rows against the build's: everything but the ignore areas must match
    old = {r["pid"]: r for f in pick for r in by_form[f]}
    new = {r["pid"]: r for r in new}
    assert set(new) == set(old), f"pages differ: {len(set(new) ^ set(old))}"
    bad = [p for p in old if {k: v for k, v in old[p].items() if k != "ignore"} != {k: v for k, v in new[p].items() if k != "ignore"}]
    assert not bad, f"{len(bad)} rows differ beyond the painting, e.g. {bad[:3]}"
    print(f"rows match the build's on all {len(new)} pages; painting is the only difference", flush=True)

    # images_off: the manual pages linked to the build's images, the bulk sample rendered above
    for r in ours:
        d = off / f"{r['pid']}.jpg"
        if not d.exists():
            os.symlink(os.path.relpath(build / "images" / f"{r['pid']}.jpg", off), d)
    train_m = [r for r in ours if r["side"] == "train" and B.trainable(r)]
    valid = [r for r in ours if r["side"] == "val" and B.trainable(r)]
    bulk = [old[p] for p in sorted(old) if B.trainable(old[p])]
    counts = {}
    for arm, images in (("paint_on", build / "images"), ("paint_off", off)):
        d = build / "coco" / arm
        if d.exists():
            sys.exit(f"{d} exists")
        counts[arm] = B.write_arm(d, train_m + bulk, valid, images, 1)
    summary = {"seed": SEED, "sample_forms": len(pick), "bulk_pages": len(bulk), "manual_pages": len(train_m),
               "painted_pages": sum(bool(r["ignore"]) for r in bulk),
               "painted_areas": sum(len(r["ignore"]) for r in bulk), "arms": counts, "forms": sorted(pick)}
    (build / "paint_test.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "forms"}, indent=1))
