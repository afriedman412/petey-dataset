"""The signature judge + Jev as a step after the hybrid's typing (Andrew, 2026-11-12, option 1): for every text or
printed box a prediction holds, the judge (model.json, split v2's train side) scores it from the page's printed words
and the predicted boxes, Jev answers for the uncertain ones (0.05..0.95 or a signing word near), and the box becomes
"printed" when judge + Jev call it a signature. A box the prediction had as printed that is not a signature stays
printed when an initials caption is beside it (signatures only, Andrew 2026-11-11; initials stay hand-written),
else becomes text. Page only: the key page's flat PDF and the predicted boxes, no blueprint.

    PYTHONPATH=<petey>:<petey>/eval venv/bin/python runs/signature_judge_2026-11-11/sig_step.py <prediction name> --pids FILE
        -> predictions/<name>_sig/<page id>.json, <name>_sig_jev.json (Jev's answers)
"""
import argparse, concurrent.futures as cf, json, re, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import extract as E   # noqa: E402
import train as T     # noqa: E402
import jev_judge as J  # noqa: E402
import petey_dataset as D  # noqa: E402

PRED = D.BENCHMARK / "predictions"
A, T_CUT = 0.4, 0.45
INITIALS = re.compile(r"initial", re.I)


def page_records(pid: str, fields: list) -> tuple[list, tuple]:
    """extract.one's per-page record for each text / printed predicted box, from the key page's flat PDF."""
    import pymupdf
    doc = pymupdf.open(str(D.KEY / "pages" / f"{pid}.pdf"))
    page = doc[0]
    pw, ph = page.rect.width, page.rect.height
    words = [w for w in page.get_text("words") if w[4].strip()]
    boxes = [tuple(f["rect"]) for f in fields]
    cue_owner = {}
    for i, w in enumerate(words):
        if E.SIGNING.match(re.sub(r"[^A-Za-z]", "", w[4])):
            d = [(E._dist(r, w), j) for j, r in enumerate(boxes)]
            if d:
                cue_owner[i] = min(d)
    ys = sorted(r[1] for r in boxes)
    out = []
    for j, (f, r) in enumerate(zip(fields, boxes)):
        if f["kind"] not in ("text", "printed"):
            continue
        line = [o for o in boxes if o is not r and E._vov(o, r) > 0.5]
        lft = [o for o in line if o[2] <= r[0] + 2]
        rgt = [o for o in line if o[0] >= r[2] - 2]
        near_l = max(lft, key=lambda o: o[2]) if lft else None
        near_r = min(rgt, key=lambda o: o[0]) if rgt else None
        own = [i for i, (d, k) in cue_owner.items() if k == j]
        cue_d = min((E._dist(r, words[i]) for i in cue_owner), default=999.0)
        owned = bool(cue_owner) and min(cue_owner.items(), key=lambda t: E._dist(r, words[t[0]]))[1][1] == j
        ctx = E._side(r, words, boxes)
        ctx["nl"] = E._side(near_l, words, boxes)["L"]["text"] if near_l else None
        ctx["nr"] = E._side(near_r, words, boxes)["L"]["text"] if near_r else None
        ctx["nr_inside"] = E._side(near_r, words, boxes)["B"]["text"] if near_r else None
        out.append({"pid": pid, "j": j, "id": f["id"], "rect": list(r), "pw": pw, "ph": ph, "n_pages": 1,
                    "n_boxes": len(boxes), "rank_y": ys.index(r[1]) / max(len(ys) - 1, 1),
                    "gap_l": round(r[0] - near_l[2], 1) if near_l else None,
                    "gap_r": round(near_r[0] - r[2], 1) if near_r else None, "n_line": len(line),
                    "own_cues": len(own), "cue_d": round(cue_d, 1), "nearest_cue_owned": owned, "ctx": ctx})
    return out, (pw, ph)


def jev_jobs(item):
    """One request per page (20 questions each): the flat page with every predicted box outlined and numbered."""
    from petey.validate import page_check as pc
    from petey.validate.jev_page import LIMITS, MODEL, image_ref
    pid, fields, ask = item
    rows = [{"boxes": [{"page": 1, "rect": f["rect"], "label": str(j + 1)}]} for j, f in enumerate(fields)]
    png, _dpi, px = pc.render(D.KEY / "pages" / f"{pid}.pdf", 1, rows, limits=LIMITS)
    ref = image_ref(png)
    items = [{"id": str(j + 1), "pixel_box": [round(v) for v in px[str(j + 1)]]} for j in range(len(fields)) if str(j + 1) in px]
    jobs = []
    ask = [j for j in ask if str(j + 1) in px]
    for i in range(0, len(ask), J.PER_REQUEST):
        qs, names = {}, {}
        for j in ask[i:i + J.PER_REQUEST]:
            box = next(it for it in items if it["id"] == str(j + 1))
            qs[f"b{j + 1}"] = {"type": "noul", "instructions": {"box": box, "question": J.QUESTION}, "criteria": J.CRITERIA}
            names[f"b{j + 1}"] = j
        body = {"model": MODEL, "state": {"form": pid, "page_number": 1, "page": ref, "fields": items}, "questions": qs}
        jobs.append((pid, body, {ref: png}, names))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("--pids", required=True)
    ap.add_argument("--no-jev", action="store_true", help="fully offline: the judge decides every box (Andrew, "
                    "2026-11-14: the issue is fully offline, not the cost) -> predictions/<name>_sigl")
    a = ap.parse_args()
    pids = json.loads(Path(a.pids).read_text())
    src, dst = PRED / a.name, PRED / f"{a.name}_{'sigl' if a.no_jev else 'sig'}"
    dst.mkdir(exist_ok=True)
    preds = {p: json.loads((src / f"{p}.json").read_text()) for p in pids if (src / f"{p}.json").exists()}
    recs = []
    for p, pr in preds.items():
        recs += page_records(p, pr["fields"])[0]
    m = json.load(open(HERE / "model.json"))
    X = T.matrix(recs, m["num_names"], np.array(m["mean"]), np.array(m["std"]), m["vocab"])
    prob = T.prob(X, np.array(m["w"]), m["b"])
    ask = {}
    for r, q in ([] if a.no_jev else zip(recs, prob)):
        near = any(J.SIG.search(r["ctx"][s]["text"]) and (s == "I" or r["ctx"][s]["gap"] < 20) for s in "ILRAB")
        if 0.05 <= q <= 0.95 or (near and q >= 0.02):
            ask.setdefault(r["pid"], []).append(r["j"])
    from petey.validate.jev_page import _key, ask_split, PRICE
    import httpx
    with cf.ProcessPoolExecutor(6) as ex:
        jobs = [j for js in ex.map(jev_jobs, [(p, preds[p]["fields"], js) for p, js in ask.items()], chunksize=2) for j in js]
    jev, tokens = {}, 0
    with httpx.Client() as client, cf.ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(ask_split, client, _key(), j[1], j[2]): j for j in jobs}
        for f in cf.as_completed(futs):
            j = futs[f]
            try:
                res = f.result()
            except Exception as e:
                print("ERROR", j[0], repr(e)[:200], flush=True)
                continue
            tokens += (res.get("usage") or {}).get("input_tokens", 0)
            for qid, jj in j[3].items():
                v = ((res.get("answers") or {}).get(qid) or {}).get("noul")
                if v is not None:
                    jev[f"{j[0]}|{jj}"] = v
    if not a.no_jev:
        (PRED / f"{a.name}_sig_jev.json").write_text(json.dumps(jev))
    sig = {}
    for r, q in zip(recs, prob):
        jv = jev.get(f"{r['pid']}|{r['j']}")
        sig[(r["pid"], r["j"])] = (A * q + (1 - A) * jv >= T_CUT) if jv is not None else q >= m["cut"]
    changed = {"to printed": 0, "to text": 0, "kept printed (initials)": 0}
    by_rec = {(r["pid"], r["j"]): r for r in recs}
    for p, pr in preds.items():
        out = json.loads(json.dumps(pr))
        for j, f in enumerate(out["fields"]):
            if (p, j) not in sig:
                continue
            if sig[(p, j)]:
                if f["kind"] != "printed":
                    changed["to printed"] += 1
                f["kind"] = "printed"
            elif f["kind"] == "printed":
                r = by_rec[(p, j)]
                if any(INITIALS.search(r["ctx"][s]["text"]) for s in "ILAB"):
                    changed["kept printed (initials)"] += 1
                else:
                    f["kind"] = "text"; changed["to text"] += 1
        (dst / f"{p}.json").write_text(json.dumps(out))
    print(f"{len(preds)} pages, {len(recs)} text / printed boxes, Jev on {sum(len(v) for v in ask.values())} "
          f"({tokens:,} tokens, ~${tokens / 1e6 * PRICE:.2f}); changes: {changed}")


if __name__ == "__main__":
    main()
