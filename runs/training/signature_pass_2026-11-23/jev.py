"""Signature pass, step 4: Jev on the candidates the judge was unsure of, the 11-13 pass's question and criteria and
blend (three_class/jev_box.py: 0.4 x judge + 0.6 x Jev >= 0.45 where Jev answered, else the judge's cut). The model
lists overlapping boxes at low scores, so each page's candidates are first collapsed to one box a spot (highest score
first, overlap 0.3); the page goes to Jev rendered unpainted, the publisher's boxes and those spots outlined and
numbered, and Jev's answer for a spot applies to every candidate on it. Then the boxes the pass would add: the accepted
candidates from detector score SMIN, one a spot.

    PYTHONPATH=.:<petey> venv/bin/python runs/training/signature_pass_2026-11-23/jev.py [--set eval] [--workers 6]
        -> [eval_]jev.json {pid|spot: noul},  [eval_]added.json {pid: [[x0, y0, x1, y1, detector score, p, jev]]}
"""
import argparse, collections, concurrent.futures as cf, hashlib, io, json, sys, uuid
from pathlib import Path

HERE = Path(__file__).parent
T3 = HERE.parents[0] / "three_class"
sys.path.insert(0, str(T3))
from jev_box import QUESTION, CRITERIA, A, T_CUT, PER_REQUEST, LONG   # noqa: E402

SJ = HERE.parents[1] / "signature_judge_2026-11-11"
SMIN, SPOT = 0.4, 0.3


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def spots(rows):
    """[(rect, [row index, ...])]: one box a spot, the highest-scoring candidate's."""
    out = []
    for k in sorted(range(len(rows)), key=lambda k: -rows[k]["score"]):
        r = rows[k]["rect"]
        for s in out:
            if iou(s[0], r) >= SPOT:
                s[1].append(k); break
        else:
            out.append((r, [k]))
    return out


def page_job(item):
    pid, pdf, pub, sp, ask_spots = item
    import pymupdf
    from PIL import Image, ImageDraw
    pymupdf.TOOLS.mupdf_display_errors(False)
    with pymupdf.open(pdf) as doc:
        if any(True for p in doc for _ in p.widgets()):
            doc.bake(annots=False, widgets=True)
        page = doc[int(pid.rsplit("__p", 1)[1]) - 1]
        z = LONG / max(page.rect.width, page.rect.height)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z), colorspace=pymupdf.csRGB, alpha=False)
        ox, oy = page.rect.x0, page.rect.y0
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    d = ImageDraw.Draw(img)
    items = []
    for n, r in enumerate([*pub, *[s[0] for s in sp]], 1):
        q = [round((r[0] - ox) * z), round((r[1] - oy) * z), round((r[2] - ox) * z), round((r[3] - oy) * z)]
        d.rectangle(q, outline=(220, 0, 0), width=2)
        d.rectangle([q[0], q[1] - 12, q[0] + 8 + 7 * len(str(n)), q[1]], fill=(220, 0, 0))
        d.text((q[0] + 2, q[1] - 12), str(n), fill=(255, 255, 255))
        items.append({"id": str(n), "pixel_box": q})
    buf = io.BytesIO(); img.save(buf, "PNG"); png = buf.getvalue()
    ref = f"page-{uuid.UUID(hashlib.md5(png).hexdigest())}"
    jobs = []
    for i in range(0, len(ask_spots), PER_REQUEST):
        qs, names = {}, {}
        for s in ask_spots[i:i + PER_REQUEST]:
            n = len(pub) + s
            qs[f"b{n + 1}"] = {"type": "noul", "instructions": {"box": items[n], "question": QUESTION}, "criteria": CRITERIA}
            names[f"b{n + 1}"] = s
        form, pg = pid.rsplit("__p", 1)
        body = {"model": None, "state": {"form": form, "page_number": int(pg), "page": ref, "fields": items}, "questions": qs}
        jobs.append((pid, body, {ref: png}, names))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="bulk", choices=["bulk", "eval"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    pre = "eval_" if a.set == "eval" else ""
    from petey.validate.jev_page import MODEL, PRICE, _key, ask_split
    import httpx
    jobs_by_form = {}
    for l in (HERE / f"{pre}jobs.jsonl").open():
        j = json.loads(l); jobs_by_form[j["form"]] = j
    J = collections.defaultdict(list)
    for l in (HERE / f"{pre}judge.jsonl").open():
        r = json.loads(l); J[r["pid"]].append(r)
    ask = json.loads((HERE / f"{pre}ask.json").read_text())
    cut = json.load(open(SJ / "model.json"))["cut"]
    page_spots, todo = {}, []
    for pid, rows in J.items():
        sp = spots(rows)
        page_spots[pid] = sp
        asked = set(ask.get(pid, []))
        s_ask = [s for s, (_, ks) in enumerate(sp) if any(rows[k]["i"] in asked for k in ks)]
        if s_ask:
            form, pg = pid.rsplit("__p", 1); j = jobs_by_form[form]
            todo.append((pid, j["pdf"], j["pub"].get(pg) or [], sp, s_ask))
    out_p = HERE / f"{pre}jev.json"
    got = json.loads(out_p.read_text()) if out_p.exists() else {}
    todo = [t for t in todo if any(f"{t[0]}|{s}" not in got for s in t[4])]
    print(f"{len(todo)} pages, {sum(len(t[4]) for t in todo)} spots to ask", flush=True)
    with cf.ProcessPoolExecutor(4) as ex:
        reqs = [r for rs in ex.map(page_job, todo, chunksize=4) for r in rs]
    for r in reqs:
        r[1]["model"] = MODEL
    tokens, errs = 0, 0
    with httpx.Client() as client, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(ask_split, client, _key(), r[1], r[2]): r for r in reqs}
        for i, f in enumerate(cf.as_completed(futs)):
            r = futs[f]
            try:
                res = f.result()
            except Exception as e:  # noqa: BLE001
                errs += 1; print("ERROR", r[0], repr(e)[:160], flush=True); continue
            tokens += (res.get("usage") or {}).get("input_tokens", 0)
            for qid, s in r[3].items():
                v = ((res.get("answers") or {}).get(qid) or {}).get("noul")
                if v is not None:
                    got[f"{r[0]}|{s}"] = v
            if i % 100 == 0:
                print(f"{i}/{len(reqs)} requests, {tokens:,} tokens (~${tokens / 1e6 * PRICE:.2f})", flush=True)
                out_p.write_text(json.dumps(got))
    out_p.write_text(json.dumps(got))
    added = {}
    for pid, rows in J.items():
        keep = []
        for s, (rect, ks) in enumerate(page_spots[pid]):
            jv = got.get(f"{pid}|{s}")
            best = max((rows[k] for k in ks if rows[k]["score"] >= SMIN), key=lambda r: r["score"], default=None)
            if best is None:
                continue
            ok = (A * best["p"] + (1 - A) * jv >= T_CUT) if jv is not None else best["p"] >= cut
            if ok:
                keep.append(best["rect"] + [best["score"], best["p"], jv])
        if keep:
            added[pid] = keep
    (HERE / f"{pre}added.json").write_text(json.dumps(added))
    print(f"done: {len(got)} Jev answers, {errs} errors, {tokens:,} tokens (~${tokens / 1e6 * PRICE:.2f}); "
          f"would add {sum(len(v) for v in added.values())} signatures on {len(added)} pages")
