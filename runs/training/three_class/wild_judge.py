"""The three-class detector (Andrew, 2026-11-13: "retrain the whole model with typing included in the data"), step 1:
signatures on the scraped pages. Publishers almost never mark a signature line as one, so v2's 37,041 scraped pages
would teach that signature lines are text. The signature judge (runs/signature_judge_2026-11-11/model.json, split v2's
train side) scores every publisher text box from the page's printed words (read here from the scraped PDFs, which stay
on the Mac); the boxes it is unsure of (0.05..0.95, or a signing word near and 0.02+) go to Jev on the box
(jev_box.py), on the page images there.

    venv/bin/python runs/training/three_class/wild_judge.py [--limit N]
        -> judge.jsonl.gz  {pid, j (index in the row's boxes), p}  every text box
           ask.json        {pid: [j, ...]}  the uncertain ones, for Jev
"""
import argparse, gzip, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
T = HERE.parent
SJ = T.parent / "signature_judge_2026-11-11"
sys.path.insert(0, str(SJ))
import extract as E   # noqa: E402
import train as TR    # noqa: E402

ACQ = T.parent / "acquisition"


def pdf_paths():
    out = {}
    for src in ("wild_gov", "wild_private"):
        for l in (ACQ / src / "fetched.jsonl").open():
            r = json.loads(l)
            if r.get("kept"):
                out[(src, r["url_id"])] = ACQ / src / "pdf" / r["sector"] / r["file_name"]
    return out


def records(item):
    """One scraped page: a record (extract.py's shape) for each publisher text box."""
    row, pdf = item
    import pymupdf
    pymupdf.TOOLS.mupdf_display_errors(False)
    try:
        page = pymupdf.open(str(pdf))[row["page"] - 1]
    except Exception:
        return []
    pw, ph = page.rect.width, page.rect.height
    words = [w for w in page.get_text("words") if w[4].strip()]
    s, (ox, oy) = row["scale"], row["origin"]
    boxes = [(x0 / s + ox, y0 / s + oy, x1 / s + ox, y1 / s + oy) for (x0, y0, x1, y1), _k in row["boxes"]]
    kinds = [k for _b, k in row["boxes"]]
    cue_owner = {}
    for i, w in enumerate(words):
        if E.SIGNING.match(re.sub(r"[^A-Za-z]", "", w[4])):
            d = [(E._dist(r, w), j) for j, r in enumerate(boxes)]
            if d:
                cue_owner[i] = min(d)
    ys = sorted(r[1] for r in boxes)
    out = []
    for j, r in enumerate(boxes):
        if kinds[j] != "text":
            continue
        line = [o for o in boxes if o is not r and E._vov(o, r) > 0.5]
        lft = [o for o in line if o[2] <= r[0] + 2]
        rgt = [o for o in line if o[0] >= r[2] - 2]
        near_l = max(lft, key=lambda o: o[2]) if lft else None
        near_r = min(rgt, key=lambda o: o[0]) if rgt else None
        cue_d = min((E._dist(r, words[i]) for i in cue_owner), default=999.0)
        owned = bool(cue_owner) and min(cue_owner.items(), key=lambda t: E._dist(r, words[t[0]]))[1][1] == j
        ctx = E._side(r, words, boxes)
        ctx["nl"] = E._side(near_l, words, boxes)["L"]["text"] if near_l else None
        ctx["nr"] = E._side(near_r, words, boxes)["L"]["text"] if near_r else None
        ctx["nr_inside"] = E._side(near_r, words, boxes)["B"]["text"] if near_r else None
        out.append({"pid": row["pid"], "j": j, "rect": list(r), "pw": pw, "ph": ph, "n_pages": 1, "n_boxes": len(boxes),
                    "rank_y": ys.index(r[1]) / max(len(ys) - 1, 1),
                    "gap_l": round(r[0] - near_l[2], 1) if near_l else None,
                    "gap_r": round(near_r[0] - r[2], 1) if near_r else None, "n_line": len(line),
                    "own_cues": sum(1 for d, k in cue_owner.values() if k == j), "cue_d": round(cue_d, 1),
                    "nearest_cue_owned": owned, "ctx": ctx})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int)
    ap.add_argument("--check", action="store_true", help="the verification set: v1's publisher-label rows of the bulk "
                    "forms Andrew validated (check_judge.jsonl.gz, check_ask.json), scored later against his labels")
    a = ap.parse_args()
    paths = pdf_paths()
    PRE = "check_" if a.check else ""
    if a.check:
        bulk = {b.split("__", 1)[1] for b in json.load(open(T.parent / "inventory/formats/v2/split_additions_2026-11-12.json"))
                if b.startswith("bulk__")}
        rows = [json.loads(l) for l in open(T / "v1/labels/wild.jsonl")]
        rows = [r for r in rows if r["form"].split("__", 1)[1] in bulk]
    else:
        rows = [json.loads(l) for l in open(T / "v2/labels/wild.jsonl")]
    rows = [r for r in rows if not r["negative"] and r["boxes"]]
    if a.limit:
        rows = rows[:a.limit]
    items = []
    for r in rows:
        uid = r["form"].split("__", 1)[1][3:]
        p = paths.get((r["src"], uid))
        if p and p.exists():
            items.append((r, p))
    print(f"{len(rows)} scraped pages with boxes, {len(items)} with their PDF", flush=True)
    m = json.load(open(SJ / "model.json"))
    names, mean, std, vocab = m["num_names"], np.array(m["mean"]), np.array(m["std"]), m["vocab"]
    w, b = np.array(m["w"]), m["b"]
    ask, n, chunk = {}, 0, []
    with gzip.open(HERE / f"{PRE}judge.jsonl.gz", "wt") as f, ProcessPoolExecutor(8) as ex:
        def flush(recs):
            global n
            if not recs:
                return
            p = TR.prob(TR.matrix(recs, names, mean, std, vocab), w, b)
            for r, q in zip(recs, p):
                f.write(json.dumps({"pid": r["pid"], "j": r["j"], "p": round(float(q), 4)}) + "\n")
                near = any(TR.SIGNING.search(r["ctx"][s]["text"]) and (s == "I" or r["ctx"][s]["gap"] < 20) for s in "ILRAB")
                if 0.05 <= q <= 0.95 or (near and q >= 0.02):
                    ask.setdefault(r["pid"], []).append(r["j"])
            n += len(recs)
        for i, recs in enumerate(ex.map(records, items, chunksize=8)):
            chunk += recs
            if len(chunk) >= 20000:
                flush(chunk); chunk = []
            if i % 2000 == 0:
                print(f"{i}/{len(items)} pages, {n} boxes scored", flush=True)
        flush(chunk)
    json.dump(ask, open(HERE / f"{PRE}ask.json", "w"))
    print(f"done: {n} text boxes scored; Jev to ask about {sum(len(v) for v in ask.values())} boxes on {len(ask)} pages")
