"""Signature judge + Jev (Andrew, 2026-11-11: "lets loop jev in"). Jev answers one question about each box the judge
is unsure of (score 0.05..0.95) or that has a signing word near it: is this where a person signs? It sees the whole
page (widgets stripped, as a flat form) with EVERY field outlined and numbered, so it can tell whose caption a
"Signature" is. Val and test sides only; how to combine Jev with the judge is picked on val, test scored once.

    venv/bin/python runs/signature_judge_2026-11-11/jev_judge.py ask     -> jev.json (cached per request)
    venv/bin/python runs/signature_judge_2026-11-11/jev_judge.py score   -> report_jev.txt
"""
import concurrent.futures as cf
import json, re, sys
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np

HERE = Path(__file__).parent
SIG = re.compile(r"\b(sign|signs|signed|signer|signers|signature|signatures|signatory|signing|firma)\b", re.I)
QUESTION = ("`page` is one page of a blank form; every fillable box is outlined in red with its number in a small red "
            "tag at its top-left, and `fields` gives each number's pixel box. Look at the box tagged `box.id`: is it "
            "the place where a person puts their handwritten signature?")
CRITERIA = {
    "true": "A person signs their name by hand in this box (a signature line or signature box).",
    "false": "Something else goes here: the date of signing, a printed or typed name, a title or position, initials, "
             "an address, phone or other information, even when the box sits next to a signature line or its caption "
             "mentions signing (\"Date of Signature\", \"Name of signer\", \"Title of person signing\").",
}
PER_REQUEST = 20


def uncertain():
    """{(bid, id)}: val / test boxes the judge scores 0.05..0.95, or with a signing word near them (score >= 0.02)."""
    p = {}
    for l in open(HERE / "scores.jsonl"):
        r = json.loads(l)
        p[(r["bid"], r["id"])] = r["p"]
    out = set()
    for l in open(HERE / "fields.jsonl"):
        r = json.loads(l)
        k = (r["bid"], r["id"])
        if r["side"] not in ("val", "test") or k not in p:
            continue
        near = any(SIG.search(r["ctx"][s]["text"]) and (s == "I" or r["ctx"][s]["gap"] < 20) for s in "ILRAB")
        if 0.05 <= p[k] <= 0.95 or (near and p[k] >= 0.02):
            out.add(k)
    return out


def form_jobs(item):
    from petey.validate import page_check as pc
    from petey.validate.jev_is_field import flat_copy
    from petey.validate.jev_page import LIMITS, MODEL, image_ref
    from petey_dataset.blueprints import blueprint_paths, working_path, load, resolve_blank, widgets
    bid, ask_ids = item
    bp = load(working_path(bid, blueprint_paths()))
    flat = flat_copy(resolve_blank(bp))
    per_page = defaultdict(list)
    for n, s in (bp.get("fields") or {}).items():
        if isinstance(s, dict):
            for w in widgets(s):
                if w.get("rect") and w.get("page"):
                    per_page[w["page"]].append((s.get("x_petey_id"), w["rect"]))
    jobs = []
    for page_no, boxes in sorted(per_page.items()):
        want = [fid for fid, _ in boxes if fid in ask_ids]
        if not want:
            continue
        num = {}
        rows = []
        for fid, rect in boxes:
            if fid not in num:
                num[fid] = str(len(num) + 1)
            rows.append({"boxes": [{"page": page_no, "rect": rect, "label": num[fid]}]})
        png, _dpi, px = pc.render(flat, page_no, rows, limits=LIMITS)
        ref = image_ref(png)
        items = [{"id": num[fid], "pixel_box": [round(v) for v in px[num[fid]]]} for fid, _ in boxes if num[fid] in px]
        seen = set()
        items = [it for it in items if not (it["id"] in seen or seen.add(it["id"]))]
        ask = [fid for fid in dict.fromkeys(want) if num[fid] in px]
        for i in range(0, len(ask), PER_REQUEST):
            qs, names = {}, {}
            for fid in ask[i:i + PER_REQUEST]:
                box = next(it for it in items if it["id"] == num[fid])
                qs[f"b{num[fid]}"] = {"type": "noul", "instructions": {"box": box, "question": QUESTION}, "criteria": CRITERIA}
                names[f"b{num[fid]}"] = fid
            body = {"model": MODEL, "state": {"form": bp.get("name"), "page_number": page_no, "page": ref, "fields": items},
                    "questions": qs}
            jobs.append((bid, page_no, body, {ref: png}, names))
    return jobs


def ask_all():
    from petey.validate.jev_page import _key, ask_split, PRICE
    u = uncertain()
    by = defaultdict(set)
    for bid, fid in u:
        by[bid].add(fid)
    print(f"{len(u)} boxes on {len(by)} forms", flush=True)
    with cf.ProcessPoolExecutor(6) as ex:
        jobs = [j for js in ex.map(form_jobs, by.items(), chunksize=4) for j in js]
    print(f"{len(jobs)} requests on {len({(j[0], j[1]) for j in jobs})} pages", flush=True)
    key = _key()
    out, tokens, errs = {}, 0, 0
    path = HERE / "jev.json"
    if path.exists():
        out = json.loads(path.read_text())
    with httpx.Client() as client, cf.ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(ask_split, client, key, j[2], j[3]): j for j in jobs}
        for i, f in enumerate(cf.as_completed(futs)):
            j = futs[f]
            try:
                res = f.result()
            except Exception as e:
                errs += 1
                print("ERROR", j[0], j[1], repr(e)[:200], flush=True)
                continue
            tokens += (res.get("usage") or {}).get("input_tokens", 0)
            for qid, fid in j[4].items():
                v = ((res.get("answers") or {}).get(qid) or {}).get("noul")
                if v is not None:
                    out[f"{j[0]}|{fid}"] = v
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} requests, {len(out)} answers, {tokens:,} tokens", flush=True)
                path.write_text(json.dumps(out))
    path.write_text(json.dumps(out))
    print(f"done: {len(out)} answers, {errs} errors, input tokens {tokens:,} (~${tokens / 1e6 * PRICE:.2f})", flush=True)


def prf(y, hit):
    tp = int((hit & (y == 1)).sum()); fp = int((hit & (y == 0)).sum()); fn = int((~hit & (y == 1)).sum())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return P, R, 2 * P * R / max(P + R, 1e-9), tp, fp, fn


def score():
    jev = json.loads((HERE / "jev.json").read_text())
    cut0 = json.load(open(HERE / "model.json"))["cut"]
    cards = {c["code"]: c for c in json.load(open(HERE / "errors_sheet" / "cards.json"))}
    fix = {}
    for v in json.load(open(HERE / "errors_sheet" / "verdicts.json")):
        c = cards[v["code"]]
        fix[(c["bid"], c["id"])] = None if v["invalid"] or v["verdict"] not in ("yes", "no", "adj") else int(v["verdict"] == "yes")
    rows = defaultdict(list)
    for l in open(HERE / "scores.jsonl"):
        r = json.loads(l)
        y = fix.get((r["bid"], r["id"]), r["label"]) if r["side"] == "test" else r["label"]
        if y is not None:
            rows[r["side"]].append((r["p"], jev.get(f"{r['bid']}|{r['id']}"), y))
    def decide(side, a, t):
        p = np.array([q for q, j, y in rows[side]]); j = np.array([np.nan if j is None else j for q, j, y in rows[side]])
        y = np.array([y for q, j, y in rows[side]])
        s = np.where(np.isnan(j), p, a * p + (1 - a) * np.nan_to_num(j))
        cut = np.where(np.isnan(j), cut0, t)
        return prf(y, s >= cut)
    out = []
    for side in ("val", "test"):
        n = sum(1 for q, j, y in rows[side] if j is not None)
        out.append(f"{side}: {len(rows[side])} boxes, Jev asked on {n}; judge alone: P {decide(side, 1.0, cut0)[0]:.3f} "
                   f"R {decide(side, 1.0, cut0)[1]:.3f} F1 {decide(side, 1.0, cut0)[2]:.3f}")
    best = max(((a, t, decide("val", a, t)[2]) for a in np.arange(0, 1.01, 0.1) for t in np.arange(0.1, 0.91, 0.05)),
               key=lambda x: x[2])
    a, t, f1 = best
    for side in ("val", "test"):
        P, R, F, tp, fp, fn = decide(side, a, t)
        out.append(f"{side} judge + Jev (weight on judge {a:.1f}, cut {t:.2f} on the asked boxes): P {P:.3f} R {R:.3f} "
                   f"F1 {F:.3f}  tp {tp} fp {fp} fn {fn}")
    for side in ("val", "test"):
        P, R, F, tp, fp, fn = decide(side, 0.0, 0.5)
        out.append(f"{side} Jev alone on the asked boxes (cut 0.5): P {P:.3f} R {R:.3f} F1 {F:.3f}  tp {tp} fp {fp} fn {fn}")
    (HERE / "report_jev.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"ask": ask_all, "score": score}[sys.argv[1]]()
