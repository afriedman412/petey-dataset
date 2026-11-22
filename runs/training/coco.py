"""Step 2 (format) of docs/PLAN_TRAINING_RUN_2026-11-09.md: the exported pages (export.py) as COCO datasets in the
layout rfdetr trains from (dataset_dir/{train,valid,test}/_annotations.coco.json, images beside the file), one dataset
an arm (two arms, Andrew 2026-11-09: ours as the control, both as the candidate; no scraped-only arm):

    ours    our validated train-side pages              valid = our val-side pages (both arms)
    both    our train-side pages and the scraped pages together

One class, "field" (category id 1). Negatives are images with no annotations. Images are relative symlinks into
runs/training/v1/images, so one copy serves every arm and a tar of runs/training/v1 (images, labels, coco) is the
upload: `tar czf v1.tgz -C runs/training v1` (symlinks kept). Boxes are COCO [x, y, w, h] in pixels of the 144 dpi
image. Pages with fewer than MIN_BOXES boxes (and not negatives) are left out of training.

    venv/bin/python runs/training/coco.py
"""
import collections, json, os
from pathlib import Path

OUT = Path(__file__).parent / os.environ.get("TRAINING_SET", "v1")
MIN_BOXES = 1
# CLASSES=3 (2026-11-13, the three-class detector): a category a kind, text / choice / printed (hand-written)
CLASSES = int(os.environ.get("CLASSES", "1"))
CATEGORY = {"text": 1, "choice": 2, "checkbox": 2, "radio": 2, "printed": 3, "signature": 3}
CATEGORIES = ([{"id": 1, "name": "field", "supercategory": "none"}] if CLASSES == 1 else
              [{"id": 1, "name": "text", "supercategory": "field"}, {"id": 2, "name": "choice", "supercategory": "field"},
               {"id": 3, "name": "printed", "supercategory": "field"}])
ARMS = {"ours": ("ours",), "both": ("ours", "wild")}      # two arms (Andrew, 2026-11-09: "ours and both is fine")


def drop_ignored(rows, ignored):
    """Rows of forms ignored on the review page left out (Andrew, 2026-11-21: "ignored is ignored, stays out of
    everything"), matched on the id after the section prefix, so a scraped form ignored as bulk__wg_x drops wild__wg_x."""
    gone = {k.split("__", 1)[-1] for k in ignored}
    return [r for r in rows if r["form"].split("__", 1)[-1] not in gone]


def rows(which):
    """The set's exported pages, ignored forms left out; the wild set filtered to what decide.json keeps now (export may
    hold more)."""
    from petey_dataset import ignored_forms
    f = OUT / "labels" / f"{which}.jsonl"
    out = drop_ignored([json.loads(l) for l in f.open()] if f.exists() else [], ignored_forms.load())
    if which == "wild":
        dec = json.load((OUT.parent / "screen" / "decide.json").open())
        keep = {f"wild__{'wg_' if src == 'wild_gov' else 'wp_'}{uid}__p{pg}" for src, uid, pg in dec["kept"] + dec["negatives"]}
        out = [r for r in out if r["pid"] in keep]
    return out


def write(split_dir, pages):
    split_dir.mkdir(parents=True, exist_ok=True)
    for f in split_dir.iterdir():
        if f.is_symlink() or f.name == "_annotations.coco.json":
            f.unlink()
    images, anns = [], []
    for i, r in enumerate(pages):
        name = f"{r['pid']}.jpg"
        os.symlink(os.path.relpath(OUT / r["img"], split_dir), split_dir / name)
        images.append({"id": i, "file_name": name, "width": r["px"][0], "height": r["px"][1],
                       "form": r["form"], "page": r["page"], "set": r["set"], "side": r["side"]})
        for (x0, y0, x1, y1), kind in r["boxes"]:
            w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
            anns.append({"id": len(anns), "image_id": i, "category_id": 1 if CLASSES == 1 else CATEGORY.get(kind, 1), "bbox": [round(x0, 1), round(y0, 1), round(w, 1), round(h, 1)],
                         "area": round(w * h, 1), "iscrowd": 0, "kind": kind})
    json.dump({"info": {"description": f"Petey field detector training data {OUT.name}", "made": "2026-11-09"},
               "categories": CATEGORIES, "images": images, "annotations": anns},
              (split_dir / "_annotations.coco.json").open("w"))
    return len(images), len(anns), sum(1 for r in pages if r["negative"])


if __name__ == "__main__":
    R = {w: rows(w) for w in ("ours", "wild")}
    valid = [r for r in R["ours"] if r["side"] == "val" and (r["negative"] or len(r["boxes"]) >= MIN_BOXES)]
    summary = {}
    for arm, sets in ARMS.items():
        train = [r for w in sets for r in R[w] if r["side"] == "train" and (r["negative"] or len(r["boxes"]) >= MIN_BOXES)]
        d = OUT / "coco" / arm
        ti = write(d / "train", train)
        vi = write(d / "valid", valid)
        if (d / "test").exists() or (d / "test").is_symlink():
            (d / "test").unlink() if (d / "test").is_symlink() else None
        if not (d / "test").exists():
            os.symlink("valid", d / "test")
        summary[arm] = {"train": {"images": ti[0], "boxes": ti[1], "negatives": ti[2]}, "valid": {"images": vi[0], "boxes": vi[1], "negatives": vi[2]}}
        print(f"{arm:5s} train {ti[0]:6d} images {ti[1]:7d} boxes ({ti[2]} negatives)   valid {vi[0]} images {vi[1]} boxes")
    json.dump(summary, (OUT / "coco" / "summary.json").open("w"), indent=1)
