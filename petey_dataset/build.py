"""The dataset built from one commit (petey/docs/PLAN_DATASET_BUILD_2026-11-22.md, step 2; manual half).

scripts/build_dataset.py checks out the commit cleanly (a git worktree: no review drafts, no stray files), gives it
only the checksum-listed blanks (registry/pdfs/source_pdfs.json), and runs `run` there into runs/builds/<commit>/:

    key/<side>/                the key by side as the commit makes it (petey_dataset.benchmark.sides), page PDFs too;
                               compared with the committed key (runs/benchmark/<side>), the differences reported
    images/<page id>.jpg       every page of the key (all sides, empty pages too), rendered from its flat page PDF
                               at 144 dpi, saved once as JPEG
    labels/ours.jsonl          a row a page: the blueprint's boxes in pixels (every box, the fields the key ignores
                               included: Andrew, 2026-11-09, "we are training a model, there's no reason to exclude
                               them now"), its text groups (indices into the boxes; 2026-11-24), side, negative (no
                               boxes), train_negative (the 1 in NEG_KEEP empty pages kept for training, chosen by the
                               page id's hash, so a new form moves no other page)
    key_pages/                 manifest.json + links to the images: what remote/predict.py reads
    coco/ours/                 train = the train side, valid = the val side (test: a link to valid, rfdetr wants one);
                               --classes 4 draws each text group's outline as a fourth class beside the boxes
    coco/fold<k>/, folds.json, kfold_pids/
                               the manual-only k-fold (Andrew, 2026-11-22): k = 7, fold 0 IS the test side (trained
                               on the train side, valid = the val side); folds 1-6 split the other forms, groups kept
                               whole (split group and publisher), stratified (2026-11-25,
                               petey/docs/PLAN_FOLD_STRATIFICATION_2026-11-25.md): balanced at once on boxes, comb
                               cells, text groups, printed, open lines, choice fields and pages with boxes, each fold's composition
                               and a check against STRATIFY's bands in folds.json; each trains on every other fold less
                               a tenth of their groups (its valid)
    manifest.json              the commit, the inputs per form (blueprint, verdicts, blank), the shared inputs, the
                               code, tool versions, settings, and a checksum of every image and label row

    labels/bulk.jsonl, coco/both  with --bulk: the bulk half (petey_dataset.bulk), its pages beside the manual ones in
                               images/; both = the train side and the bulk pages, valid = the val side

Noise and speckle are training randomness, never saved here.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable, Optional

import petey_dataset as D

SCALE = 2.0                                  # 144 dpi
JPEG_Q = 85
NEG_KEEP = 4
FOLDS = 7
FOLD_SEED = 7
VALID_SHARE = 10                             # a fold's valid: 1 in VALID_SHARE of its training groups
# what folds 1-6 are balanced on, each with the band its fold total should sit in around the folds' mean (2026-11-25,
# petey/docs/PLAN_FOLD_STRATIFICATION_2026-11-25.md); measures come from the labels and the page alone, never a model
STRATIFY = {"boxes": 0.10, "comb_cells": 0.10, "text_groups": 0.20, "printed": 0.20, "open": 0.20, "choice": 0.10,
            "pages": 0.10}
CLASSES = {1: {"text": 1, "choice": 1, "checkbox": 1, "radio": 1, "printed": 1, "signature": 1},
           3: {"text": 1, "choice": 2, "checkbox": 2, "radio": 2, "printed": 3, "signature": 3},
           # 4 (2026-11-24, petey/docs/PLAN_GROUPING_2026-11-24.md step 5): the three classes and a text group's
           # outline (the box around a comb's cells, a date's three boxes) as a fourth; a found box belongs to the
           # outline it sits in. Choice groups are not drawn (grouping is text groups only, Andrew 2026-11-24)
           4: {"text": 1, "choice": 2, "checkbox": 2, "radio": 2, "printed": 3, "signature": 3, "group": 4}}
CATEGORIES = {1: [{"id": 1, "name": "field", "supercategory": "none"}],
              3: [{"id": 1, "name": "text", "supercategory": "field"}, {"id": 2, "name": "choice", "supercategory": "field"},
                  {"id": 3, "name": "printed", "supercategory": "field"}]}
CATEGORIES[4] = CATEGORIES[3] + [{"id": 4, "name": "group", "supercategory": "group"}]
SIDES = ("train", "val", "test")
PINNED = ("pymupdf", "pillow")               # pyproject.toml pins them; a build refuses other versions
# what a build reads besides the forms' own files (their blueprints, verdicts and blanks)
SHARED = ["runs/benchmark/split.json", "runs/benchmark/ignored_pages.json", "runs/benchmark/ignored_fields.json",
          "runs/hand_review/ignored_forms.json", "runs/hand_review/form_about.json", "registry/pdfs/source_pdfs.json"]
CODE = ["petey_dataset", "scripts/build_dataset.py", "pyproject.toml"]


# ---- small pieces ----

def train_negative(pid: str) -> bool:
    """An empty page kept for training: 1 in NEG_KEEP, by the page id alone."""
    return int(hashlib.sha1(pid.encode()).hexdigest(), 16) % NEG_KEEP == 0


def text_groups(fields: list[dict]) -> list[list[int]]:
    """The groups of a key page whose fields are all text or printed (a comb's cells, a date in boxes), as indices
    into `fields`; a choice group is not a text group. `fields` is a key page's {fields, groups} dict."""
    at = {f["id"]: i for i, f in enumerate(fields["fields"])}
    out = []
    for g in fields.get("groups") or []:
        idx = [at[i] for i in g if i in at]
        if len(idx) >= 2 and all(fields["fields"][i]["kind"] != "choice" for i in idx):
            out.append(sorted(idx))
    return out


def outline(boxes: list, idx: list[int]) -> list[float]:
    """The box around the boxes at `idx` ([[x0, y0, x1, y1], kind] rows)."""
    rs = [boxes[i][0] for i in idx]
    return [min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs)]


def to_px(r, origin) -> list[float]:
    return [round((r[0] - origin[0]) * SCALE, 1), round((r[1] - origin[1]) * SCALE, 1),
            round((r[2] - origin[0]) * SCALE, 1), round((r[3] - origin[1]) * SCALE, 1)]


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def row_sha(row: dict) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def render(job: tuple[str, str]) -> tuple[str, Optional[dict], int, Optional[str]]:
    """(page id, flat page PDF, JPEG to write) -> (page id, {pt, px, origin}, words in the text layer, error)."""
    pid, pdf, dst = job
    try:
        import pymupdf
        pymupdf.TOOLS.mupdf_display_errors(False)
        with pymupdf.open(pdf) as doc:
            page = doc[0]
            pix = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), colorspace=pymupdf.csRGB, alpha=False)
            Path(dst).write_bytes(pix.tobytes("jpeg", jpg_quality=JPEG_Q))
            return pid, {"pt": [round(page.rect.width, 2), round(page.rect.height, 2)], "px": [pix.width, pix.height],
                         "origin": [round(page.rect.x0, 2), round(page.rect.y0, 2)]}, len(page.get_text("words")), None
    except Exception as e:  # noqa
        return pid, None, 0, f"{type(e).__name__}: {e}"


def tool_versions() -> dict:
    import PIL
    import pymupdf
    return {"python": sys.version.split()[0], "pymupdf": pymupdf.__version__, "pillow": PIL.__version__}


def pins(pyproject: Path) -> dict[str, str]:
    """{package: version} of the `==` pins in pyproject.toml."""
    import re
    return {m.group(1).lower(): m.group(2) for m in re.finditer(r'"([A-Za-z0-9_.-]+)==([^"]+)"', Path(pyproject).read_text())}


def git_blobs(root: Path, paths: Iterable[str], rev: str = "HEAD") -> dict[str, str]:
    """{path: object id} at rev for the paths (files, or folders as tree ids)."""
    out = {}
    for p in paths:
        r = subprocess.run(["git", "rev-parse", f"{rev}:{p}"], cwd=root, capture_output=True, text=True)
        out[p] = r.stdout.strip() if r.returncode == 0 else None
    return out


def tree_blobs(root: Path, rev: str = "HEAD") -> dict[str, str]:
    """{path: blob id} of every file at rev (one git call)."""
    r = subprocess.run(["git", "ls-tree", "-r", rev], cwd=root, capture_output=True, text=True, check=True)
    out = {}
    for line in r.stdout.splitlines():
        meta, path = line.split("\t", 1)
        out[path] = meta.split()[2]
    return out


# ---- folds ----

def groups(forms: Iterable[str], split: dict[str, dict], about: dict[str, dict]) -> dict[str, str]:
    """{form: group}: forms joined when they share a split group or a publisher (union of both)."""
    forms = sorted(forms)
    parent = {f: f for f in forms}

    def find(f):
        while parent[f] != f:
            parent[f] = parent[parent[f]]
            f = parent[f]
        return f

    by = collections.defaultdict(list)
    for f in forms:
        g = (split.get(f) or {}).get("group")
        if g:
            by[("group", g)].append(f)
        p = (about.get(f) or {}).get("publisher")
        if p:
            by[("publisher", p)].append(f)
    for fs in by.values():
        for f in fs[1:]:
            a, b = find(fs[0]), find(f)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {f: find(f) for f in forms}


def form_measures(rows: list[dict], open_of: dict[str, int], words: dict[str, int]) -> dict[str, collections.Counter]:
    """{form: Counter}: boxes, comb cells (boxes in text groups), text groups, printed, choice, open lines (the key's
    `open` text fields, `open_of` by page id), pages with boxes and the words on them (`words` by page id)."""
    m = collections.defaultdict(collections.Counter)
    for r in rows:
        c, bx = m[r["form"]], r["boxes"]
        c["boxes"] += len(bx)
        c["comb_cells"] += sum(len(g) for g in r.get("groups") or [])
        c["text_groups"] += len(r.get("groups") or [])
        c["printed"] += sum(k in ("printed", "signature") for _, k in bx)
        c["choice"] += sum(k in ("choice", "checkbox", "radio") for _, k in bx)
        c["open"] += open_of.get(r["pid"], 0)
        if bx:
            c["pages"] += 1
            c["words"] += words.get(r["pid"], 0)
    return m


def make_folds(side_of: dict[str, str], group_of: dict[str, str], measures: dict[str, dict], k: int = FOLDS,
               seed: int = FOLD_SEED, targets: Iterable[str] = tuple(STRATIFY)) -> dict[str, int]:
    """{form: fold}: fold 0 = the test side; the other forms' groups into folds 1..k-1, balanced on every target at
    once: the cost is the sum over folds and targets of the squared relative distance from the folds' mean; groups go
    heaviest first (by their summed share of each target) to the fold that adds least cost, ties at random by seed,
    then groups are moved and swapped between folds while that lowers the cost. A group with forms on the test side
    and elsewhere keeps its test forms in fold 0 (the split decides the test side; only the rest are grouped)."""
    rng = random.Random(seed)
    fold = {f: 0 for f, s in side_of.items() if s == "test"}
    rest = collections.defaultdict(list)
    for f, s in side_of.items():
        if s != "test":
            rest[group_of.get(f, f)].append(f)
    gs, n = sorted(rest), k - 1
    vec = {g: [sum((measures.get(f) or {}).get(t, 0) for f in rest[g]) for t in targets] for g in gs}
    mean = [sum(vec[g][j] for g in gs) / n for j in range(len(targets))]
    use = [j for j, m in enumerate(mean) if m > 0]

    def cost(load):
        return sum(((load[j] - mean[j]) / mean[j]) ** 2 for j in use)

    def plus(load, v, sign=1):
        return [a + sign * b for a, b in zip(load, v)]

    load, at = [[0] * len(targets) for _ in range(n)], {}
    for g in sorted(gs, key=lambda g: (-sum(vec[g][j] / mean[j] for j in use), rng.random())):
        i = min(range(n), key=lambda i: (cost(plus(load[i], vec[g])) - cost(load[i]), rng.random()))
        load[i], at[g] = plus(load[i], vec[g]), i
    now = [cost(x) for x in load]

    def better(a, b, d):
        """Moving `d` from fold a to fold b lowers the cost: do it."""
        la, lb = plus(load[a], d, -1), plus(load[b], d)
        ca, cb = cost(la), cost(lb)
        if ca + cb < now[a] + now[b] - 1e-12:
            load[a], load[b], now[a], now[b] = la, lb, ca, cb
            return True
        return False

    for _ in range(50):
        moved = False
        for g in gs:                                                   # moves
            for b in range(n):
                if b != at[g] and better(at[g], b, vec[g]):
                    at[g], moved = b, True
        for x, g in enumerate(gs):                                     # swaps
            for h in gs[x + 1:]:
                a, b = at[g], at[h]
                if a != b and better(a, b, [p - q for p, q in zip(vec[g], vec[h])]):
                    at[g], at[h], moved = b, a, True
        if not moved:
            break
    for g in gs:
        for f in rest[g]:
            fold[f] = at[g] + 1
    return fold


def composition(fold_of: dict[str, int], measures: dict[str, dict], k: int = FOLDS) -> dict[int, dict]:
    """{fold: every measure summed over its forms, with the forms count}."""
    out = {i: collections.Counter() for i in range(k)}
    for f, i in fold_of.items():
        out[i].update(measures.get(f) or {})
        out[i]["forms"] += 1
    return {i: dict(c) for i, c in out.items()}


def fold_check(fold_of: dict[str, int], measures: dict[str, dict], group_of: dict[str, str],
               bands: dict[str, float] = STRATIFY, k: int = FOLDS) -> dict[int, dict]:
    """Folds 1..k-1 against the bands: {fold: {target: {n, off (relative to the folds' mean), ok, group}}}. `group`
    names a group of the fold that holds more than mean x (1 + band) by itself, when there is one: groups are never
    split, so that fold cannot sit in the band (the comb-heavy SSA forms, 2026-11-25)."""
    comp = composition(fold_of, measures, k)
    per_group = collections.defaultdict(collections.Counter)
    for f, i in fold_of.items():
        if i:
            per_group[(i, group_of.get(f, f))].update(measures.get(f) or {})
    out = {}
    for t, band in bands.items():
        mean = sum(comp[i].get(t, 0) for i in range(1, k)) / (k - 1)
        for i in range(1, k):
            v = comp[i].get(t, 0)
            off = (v - mean) / mean if mean else 0.0
            big = [g for (j, g), c in per_group.items() if j == i and c[t] > mean * (1 + band)]
            out.setdefault(i, {})[t] = {"n": v, "off": round(off, 4), "ok": abs(off) <= band,
                                        "group": max(big, key=lambda g: per_group[(i, g)][t]) if big else None}
    return out


def composition_table(comp: dict[int, dict], check: dict[int, dict]) -> list[str]:
    """The folds' composition as printed lines, a flag on any target out of its band."""
    lines = ["fold  forms  pages  boxes  comb cells (share)  text groups  printed  open  choice  boxes/page  words/page"]
    for i, c in sorted(comp.items()):
        g = lambda t: c.get(t, 0)                                      # noqa: E731
        lines.append(f"{i:>4}  {g('forms'):>5}  {g('pages'):>5}  {g('boxes'):>5}  {g('comb_cells'):>6} ({g('comb_cells') / max(g('boxes'), 1):5.1%})"
                     f"  {g('text_groups'):>11}  {g('printed'):>7}  {g('open'):>4}  {g('choice'):>6}"
                     f"  {g('boxes') / max(g('pages'), 1):>10.1f}  {g('words') / max(g('pages'), 1):>10.1f}")
    for i, ts in sorted(check.items()):
        for t, x in ts.items():
            if not x["ok"]:
                lines.append(f"  fold {i}: {t} {x['off']:+.0%} from the folds' mean, outside +-{STRATIFY.get(t, 0):.0%}"
                             + (f" (group {x['group']} alone is over the band; groups are never split)" if x["group"] else ""))
    return lines


def fold_valid(train_forms: list[str], group_of: dict[str, str], seed: int, k: int) -> set[str]:
    """A fold's valid forms: 1 in VALID_SHARE of its training groups, by seed and fold."""
    gs = sorted({group_of.get(f, f) for f in train_forms})
    random.Random(seed * 1000 + k).shuffle(gs)
    keep = set(gs[:max(1, len(gs) // VALID_SHARE)])
    return {f for f in train_forms if group_of.get(f, f) in keep}


# ---- COCO ----

def write_coco(d: Path, rows: list[dict], images: Path, classes: int) -> dict:
    """One rfdetr split folder: links to the images and _annotations.coco.json. Counts."""
    d.mkdir(parents=True, exist_ok=True)
    imgs, anns = [], []
    for i, r in enumerate(rows):
        name = f"{r['pid']}.jpg"
        os.symlink(os.path.relpath(images / name, d), d / name)
        imgs.append({"id": i, "file_name": name, "width": r["px"][0], "height": r["px"][1], "form": r["form"],
                     "page": r["page"], "side": r["side"]})
        drawn = list(r["boxes"])
        if classes == 4:
            drawn += [[outline(r["boxes"], g), "group"] for g in r.get("groups") or []]
        for (x0, y0, x1, y1), kind in drawn:
            w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
            anns.append({"id": len(anns), "image_id": i, "category_id": CLASSES[classes].get(kind, 1),
                         "bbox": [round(x0, 1), round(y0, 1), round(w, 1), round(h, 1)], "area": round(w * h, 1),
                         "iscrowd": 0, "kind": kind})
    (d / "_annotations.coco.json").write_text(json.dumps({"info": {"description": "Petey field detector, dataset build"},
                                                          "categories": CATEGORIES[classes], "images": imgs,
                                                          "annotations": anns}))
    return {"images": len(imgs), "boxes": len(anns), "negatives": sum(1 for r in rows if not r["boxes"])}


def write_arm(d: Path, train: list[dict], valid: list[dict], images: Path, classes: int) -> dict:
    out = {"train": write_coco(d / "train", train, images, classes), "valid": write_coco(d / "valid", valid, images, classes)}
    os.symlink("valid", d / "test")
    return out


def trainable(r: dict) -> bool:
    return bool(r["boxes"]) or r["train_negative"]


# ---- the key against the committed one ----

def compare_key(built: Path, committed: Path) -> dict:
    """Per side: pages the same, differing, only in the build, only in the committed key (page ids, a few)."""
    out = {}
    for side in SIDES:
        a = {p.stem: p for p in (built / side).glob("*.json") if p.name != "index.json"}
        b = {p.stem: p for p in (committed / side).glob("*.json") if p.name != "index.json"}
        differ = sorted(p for p in set(a) & set(b) if json.loads(a[p].read_text()) != json.loads(b[p].read_text()))
        out[side] = {"same": len(set(a) & set(b)) - len(differ), "differ": differ,
                     "only in the build": sorted(set(a) - set(b)), "only committed": sorted(set(b) - set(a))}
    return out


# ---- the build ----

def build_bulk(out: Path, forms: Iterable[str], images: Path, workers: int, log=print) -> tuple[list[dict], dict]:
    """The bulk half (petey_dataset.bulk): rows written to labels/bulk.jsonl, images beside the manual ones. Returns
    (rows, counts)."""
    from petey_dataset import bulk as BK, ignored_forms, pdfs as P
    excluded = set(json.loads(BK.EXCLUDED.read_text())["forms"])
    todo, left = BK.pages(set(forms), set(ignored_forms.load()), excluded)
    sigs, adds = BK.signature_boxes(), BK.added_signatures()
    per_form = collections.defaultdict(list)
    for p in todo:
        per_form[p["form"]].append(p)
    jobs = []
    for form, ps in sorted(per_form.items()):
        p0 = ps[0]
        pids = [f"{form}__p{p['page']}" for p in ps]
        jobs.append((form, str(P.AREAS[p0["area"]][0] / p0["file"]), sorted((p["page"], p["negative"]) for p in ps),
                     {i: sigs[i] for i in pids if i in sigs}, str(images),
                     SCALE, JPEG_Q, {"area": p0["area"], "site": p0["site"], "sector": p0["sector"]},
                     {i: adds[i] for i in pids if i in adds}))
    log(f"bulk: {len(todo)} pages on {len(jobs)} forms; left out {dict(left)}")
    rows, errors = [], {}
    with Pool(workers) as pool:
        for i, (rs, err) in enumerate(pool.imap_unordered(BK.build_form, jobs, chunksize=4), 1):
            rows += rs
            if err:
                errors[err.split(":", 1)[0]] = err
            if i % 1000 == 0:
                log(f"  {i} / {len(jobs)} bulk forms")
    rows.sort(key=lambda r: r["pid"])
    with (out / "labels" / "bulk.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    counts = {"pages": len(rows), "forms": len({r["form"] for r in rows}), "boxes": sum(len(r["boxes"]) for r in rows),
              "printed": sum(k == "printed" for r in rows for _, k in r["boxes"]),
              "negatives kept": sum(r["train_negative"] for r in rows),
              "left out": dict(left), "errors": errors}
    return rows, counts


def run(out: Path, *, classes: int = 1, fold_seed: int = FOLD_SEED, workers: int = 6, bulk: bool = False,
        log=print) -> dict:
    """Build into `out` from the dataset at D.ROOT (a clean checkout of one commit). Returns the manifest."""
    from petey_dataset import split as SP
    from petey_dataset.benchmark import sides as SD
    from petey_dataset.publisher import about as publisher_about
    root, out = D.ROOT, Path(out)
    want, have = pins(root / "pyproject.toml"), tool_versions()
    wrong = {p: (have[p], want[p]) for p in PINNED if p in want and have[p] != want[p]}
    if wrong:
        raise SystemExit("installed versions differ from the pins: " + ", ".join(f"{p} {h} (pinned {w})" for p, (h, w) in wrong.items()))
    out.mkdir(parents=True, exist_ok=False)

    log("forms with a fresh structure check ...")
    paths = D.blueprint_paths()
    forms = SD.structure_checked(paths)
    split = SP.load()
    side_of = {f: r["side"] for f, r in split.items() if f in forms}
    enc = SD.encode(forms)
    log(f"{len(forms)} forms, {len(side_of)} with a side; the key by side ...")
    key_counts = SD.build(enc, side_of, out / "key", pdfs=True)
    key_diff = compare_key(out / "key", D.BENCHMARK)

    log("rendering ...")
    images = out / "images"
    images.mkdir()
    pages = []                                     # (side, key entry)
    for side in SIDES:
        for e in json.loads((out / "key" / side / "index.json").read_text()):
            pages.append((side, e))
    jobs = [(e["page_id"], str(out / "key" / side / "pages" / f"{e['page_id']}.pdf"), str(images / f"{e['page_id']}.jpg"))
            for side, e in pages if (out / "key" / side / "pages" / f"{e['page_id']}.pdf").exists()]
    geo, words, errors = {}, {}, {}
    with Pool(workers) as pool:
        for i, (pid, g, nw, err) in enumerate(pool.imap_unordered(render, jobs, chunksize=8), 1):
            if err:
                errors[pid] = err
            else:
                geo[pid], words[pid] = g, nw
            if i % 1000 == 0:
                log(f"  {i} / {len(jobs)} pages")

    log("labels ...")
    rows = []
    for side, e in sorted(pages, key=lambda x: x[1]["page_id"]):
        pid, bid, pg = e["page_id"], e["form"], int(e["page_id"].rsplit("__p", 1)[1])
        if pid not in geo:
            continue
        g = geo[pid]
        page = enc[bid]["keys"].get(pg) or {"fields": [], "groups": []}
        boxes = [[to_px(f["rect"], g["origin"]), f["kind"]] for f in page["fields"]]
        rows.append({"pid": pid, "form": bid, "page": pg, "side": side, "negative": not boxes,
                     "train_negative": (not boxes) and train_negative(pid), **g, "scale": SCALE, "boxes": boxes,
                     "groups": text_groups(page), "img": f"images/{pid}.jpg"})
    (out / "labels").mkdir()
    with (out / "labels" / "ours.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    log("key pages, COCO, folds ...")
    kp = out / "key_pages"
    kp.mkdir()
    man = []
    for side, e in pages:
        pid = e["page_id"]
        if pid in geo:
            os.symlink(os.path.relpath(images / f"{pid}.jpg", kp), kp / f"{pid}.jpg")
            man.append({"pid": pid, "side": side, "fields": e["fields"], **geo[pid], "scale": SCALE})
    (kp / "manifest.json").write_text(json.dumps(man))

    by_side = collections.defaultdict(list)
    for r in rows:
        by_side[r["side"]].append(r)
    arms = {"ours": write_arm(out / "coco" / "ours", [r for r in by_side["train"] if trainable(r)],
                              [r for r in by_side["val"] if trainable(r)], images, classes)}
    bulk_rows, bulk_counts = [], None
    if bulk:
        bulk_rows, bulk_counts = build_bulk(out, forms, images, workers, log)
        arms["both"] = write_arm(out / "coco" / "both", [r for r in by_side["train"] + bulk_rows if trainable(r)],
                                 [r for r in by_side["val"] if trainable(r)], images, classes)

    about = publisher_about(D.HAND_REVIEW / "form_about.json")
    group_of = groups(side_of, split, about)
    open_of = {}
    for side, e in pages:
        k_ = json.loads((out / "key" / side / f"{e['page_id']}.json").read_text())
        open_of[e["page_id"]] = sum(bool(f.get("open")) for f in k_["fields"])
    measures = form_measures(rows, open_of, words)
    fold_of = make_folds(side_of, group_of, measures, FOLDS, fold_seed)
    comp, check = composition(fold_of, measures), fold_check(fold_of, measures, group_of)
    for line in composition_table(comp, check):
        log(line)
    by_form = collections.defaultdict(list)
    for r in rows:
        by_form[r["form"]].append(r)
    pids_of = collections.defaultdict(list)
    for side, e in pages:
        pids_of[e["form"]].append(e["page_id"])
    folds, kp_dir = {}, out / "kfold_pids"
    kp_dir.mkdir()
    for k in range(FOLDS):
        held = sorted(f for f, i in fold_of.items() if i == k)
        if k == 0:
            train_forms = sorted(f for f, s in side_of.items() if s == "train")
            valid_forms = set(f for f, s in side_of.items() if s == "val")
        else:
            others = sorted(f for f, i in fold_of.items() if i != k)
            valid_forms = fold_valid(others, group_of, fold_seed, k)
            train_forms = [f for f in others if f not in valid_forms]
        train = [r for f in train_forms for r in by_form[f] if trainable(r)]
        valid = [r for f in sorted(valid_forms) for r in by_form[f] if trainable(r)]
        counts = write_arm(out / "coco" / f"fold{k}", train, valid, images, classes)
        test_pids = sorted(p for f in held for p in pids_of[f])
        valid_pids = sorted(p for f in valid_forms for p in pids_of[f])
        (kp_dir / f"fold{k}.json").write_text(json.dumps({"test": test_pids, "valid": valid_pids}))
        (kp_dir / f"fold{k}_predict.json").write_text(json.dumps(sorted(set(test_pids) | set(valid_pids))))
        folds[k] = {"forms": held, "valid_forms": sorted(valid_forms), "test_pids": test_pids,
                    "held_boxes": comp[k].get("boxes", 0), "measures": comp[k], "check": check.get(k),
                    **{f"{s}_{n}": v for s, c in counts.items() for n, v in c.items()}}
    (out / "folds.json").write_text(json.dumps(folds))
    split_by_test = sum(1 for g in set(group_of.values())
                        if len({side_of[f] == "test" for f in side_of if group_of[f] == g}) > 1)

    log("manifest ...")
    blobs = tree_blobs(root)
    files = __import__("petey_dataset.pdfs", fromlist=["load"]).load("source_pdfs")["files"]
    inputs = {}
    for bid in sorted(forms):
        bp_rel = paths[bid].resolve().relative_to(root.resolve()).as_posix()
        v_rel = D.verdict_path(bid).resolve().relative_to(root.resolve()).as_posix()
        blank = D.resolve_blank(enc[bid]["bp"])
        b_rel = blank.relative_to(D.SOURCE_PDFS).as_posix() if blank else None
        inputs[bid] = {"blueprint": [bp_rel, blobs.get(bp_rel)], "verdicts": [v_rel, blobs.get(v_rel)],
                       "blank": [b_rel, (files.get(b_rel) or [None])[0]]}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    from petey_dataset import bulk as BK
    shared = SHARED + ([p.relative_to(root).as_posix() for p in (BK.SCREEN, BK.EXCLUDED, BK.SIGNATURES, BK.SIGNATURES_ADDED)]
                       + ["registry/pdfs/wild_gov.json", "registry/pdfs/wild_private.json"] if bulk else [])
    manifest = {
        "commit": commit, "half": "manual + bulk" if bulk else "manual",
        "settings": {"scale": SCALE, "jpeg_quality": JPEG_Q, "neg_keep": NEG_KEEP, "folds": FOLDS, "fold_seed": fold_seed,
                     "valid_share": VALID_SHARE, "stratify": STRATIFY, "classes": classes},
        "tools": have,
        "inputs": {"forms": inputs, "shared": git_blobs(root, shared), "code": git_blobs(root, CODE)},
        "counts": {"forms": len(forms), "pages": len(pages), "images": len(geo), "render errors": errors,
                   "key": key_counts, "rows": len(rows), "boxes": sum(len(r["boxes"]) for r in rows),
                   **({"bulk": bulk_counts} if bulk else {}),
                   "arms": arms, "groups split by the test side": split_by_test},
        "key vs committed": {s: {k: (v if isinstance(v, int) else len(v)) for k, v in d.items()} for s, d in key_diff.items()},
        "key differences": {s: {k: v[:50] for k, v in d.items() if not isinstance(v, int) and v} for s, d in key_diff.items()},
        "checksums": {"images": {pid: file_sha(images / f"{pid}.jpg") for pid in sorted(set(geo) | {r["pid"] for r in bulk_rows})},
                      "labels": {r["pid"]: row_sha(r) for r in rows + bulk_rows}},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--classes", type=int, default=1, choices=sorted(CLASSES))
    ap.add_argument("--fold-seed", type=int, default=FOLD_SEED)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--bulk", action="store_true", help="the bulk half too (petey_dataset.bulk) and the both arm")
    a = ap.parse_args()
    m = run(a.out, classes=a.classes, fold_seed=a.fold_seed, workers=a.workers, bulk=a.bulk,
            log=lambda s: print(s, flush=True))
    print(json.dumps({"commit": m["commit"], "counts": {k: v for k, v in m["counts"].items() if k != "key"},
                      "key vs committed": m["key vs committed"]}, indent=1))
