"""Signature pass, step 3: the signature judge (runs/signature_judge_2026-11-11/model.json, the 11-13 pass's judge,
fitted on split v2's train side) scores each candidate from the page's printed words around it, the same record shape
as the 11-13 pass (three_class/wild_judge.py), the page's other boxes being the publisher's plus the other candidates
from score NEIGH. Candidates from score MIN are scored; those from judge score ASK_MIN up to 0.95 (or a signing word
near and 0.002+) are listed for Jev (11-13's floor was 0.05; lowered 2026-11-23, Andrew: "send more").

    venv/bin/python runs/training/signature_pass_2026-11-23/judge.py [--set eval]
        -> [eval_]judge.jsonl {pid, i (the candidate's index on its page), rect, score, p},  [eval_]ask.json {pid: [i]}
"""
import argparse, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SJ = HERE.parents[1] / "signature_judge_2026-11-11"
sys.path.insert(0, str(SJ))
import extract as E   # noqa: E402
import train as TR    # noqa: E402

MIN, NEIGH = 0.2, 0.3
ASK_MIN = 0.005   # Jev sees every candidate the judge gives this or more (2026-11-23: the 11-13 floor of 0.05 left
                  # signature places the judge was wrongly sure of, "Reviewed & Approved by" 0.034, unasked)


def records(item):
    pid, pdf, pub, cands = item
    import pymupdf
    pymupdf.TOOLS.mupdf_display_errors(False)
    try:
        with pymupdf.open(pdf) as doc:
            page = doc[int(pid.rsplit("__p", 1)[1]) - 1]
            pw, ph = page.rect.width, page.rect.height
            words = [w for w in page.get_text("words") if w[4].strip()]
    except Exception:
        return []
    mine = [(i, tuple(b[:4])) for i, b in enumerate(cands) if b[4] >= MIN]
    boxes = [tuple(r) for r in pub] + [tuple(b[:4]) for b in cands if b[4] >= NEIGH]
    for _, r in mine:
        if r not in boxes:
            boxes.append(r)
    cue_owner = {}
    for k, w in enumerate(words):
        if E.SIGNING.match(re.sub(r"[^A-Za-z]", "", w[4])):
            d = [(E._dist(r, w), j) for j, r in enumerate(boxes)]
            if d:
                cue_owner[k] = min(d)
    ys = sorted(r[1] for r in boxes)
    out = []
    for i, r in mine:
        j = boxes.index(r)
        line = [o for o in boxes if o is not r and o != r and E._vov(o, r) > 0.5]
        lft = [o for o in line if o[2] <= r[0] + 2]
        rgt = [o for o in line if o[0] >= r[2] - 2]
        near_l = max(lft, key=lambda o: o[2]) if lft else None
        near_r = min(rgt, key=lambda o: o[0]) if rgt else None
        cue_d = min((E._dist(r, words[k]) for k in cue_owner), default=999.0)
        owned = bool(cue_owner) and min(cue_owner.items(), key=lambda t: E._dist(r, words[t[0]]))[1][1] == j
        ctx = E._side(r, words, boxes)
        ctx["nl"] = E._side(near_l, words, boxes)["L"]["text"] if near_l else None
        ctx["nr"] = E._side(near_r, words, boxes)["L"]["text"] if near_r else None
        ctx["nr_inside"] = E._side(near_r, words, boxes)["B"]["text"] if near_r else None
        out.append({"pid": pid, "i": i, "rect": list(r), "score": cands[i][4], "pw": pw, "ph": ph, "n_pages": 1,
                    "n_boxes": len(boxes), "rank_y": ys.index(r[1]) / max(len(ys) - 1, 1),
                    "gap_l": round(r[0] - near_l[2], 1) if near_l else None,
                    "gap_r": round(near_r[0] - r[2], 1) if near_r else None, "n_line": len(line),
                    "own_cues": sum(1 for d, k in cue_owner.values() if k == j), "cue_d": round(cue_d, 1),
                    "nearest_cue_owned": owned, "ctx": ctx})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="bulk", choices=["bulk", "eval"])
    a = ap.parse_args()
    pre = "eval_" if a.set == "eval" else ""
    jobs = {}
    for l in (HERE / f"{pre}jobs.jsonl").open():
        j = json.loads(l); jobs[j["form"]] = j
    items = []
    for l in (HERE / f"{pre}candidates.jsonl").open():
        c = json.loads(l)
        if not any(b[4] >= MIN for b in c["boxes"]):
            continue
        form, pg = c["pid"].rsplit("__p", 1)
        j = jobs[form]
        items.append((c["pid"], j["pdf"], j["pub"].get(pg) or [], c["boxes"]))
    m = json.load(open(SJ / "model.json"))
    names, mean, std, vocab = m["num_names"], np.array(m["mean"]), np.array(m["std"]), m["vocab"]
    w, b = np.array(m["w"]), m["b"]
    ask, n = {}, 0
    print(f"{len(items)} pages with candidates from {MIN}; judge cut {m['cut']}", flush=True)
    with (HERE / f"{pre}judge.jsonl").open("w") as f, ProcessPoolExecutor(6) as ex:
        buf = []

        def flush(recs):
            global n
            if not recs:
                return
            p = TR.prob(TR.matrix(recs, names, mean, std, vocab), w, b)
            for r, q in zip(recs, p):
                f.write(json.dumps({"pid": r["pid"], "i": r["i"], "rect": r["rect"], "score": r["score"],
                                    "p": round(float(q), 4)}) + "\n")
                near = any(TR.SIGNING.search(r["ctx"][s]["text"]) and (s == "I" or r["ctx"][s]["gap"] < 20) for s in "ILRAB")
                if ASK_MIN <= q <= 0.95 or (near and q >= 0.002):
                    ask.setdefault(r["pid"], []).append(r["i"])
            n += len(recs)

        for k, recs in enumerate(ex.map(records, items, chunksize=8)):
            buf += recs
            if len(buf) >= 20000:
                flush(buf); buf = []
            if k % 2000 == 0:
                print(f"{k}/{len(items)} pages, {n} candidates scored", flush=True)
        flush(buf)
    json.dump(ask, (HERE / f"{pre}ask.json").open("w"))
    print(f"done: {n} candidates scored; Jev to ask about {sum(len(v) for v in ask.values())} on {len(ask)} pages")
