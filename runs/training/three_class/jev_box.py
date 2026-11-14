"""Three-class detector, step 2: Jev on the scraped boxes the judge was unsure of (wild_judge.py's ask.json), on the
training page images (the publisher's boxes outlined and numbered on the JPEG with PIL, since the scraped PDFs stay on
the Mac). The question and criteria are the signature judge's (jev_judge.py). Then every text box gets a call:
0.4 x judge + 0.6 x Jev >= 0.45 where Jev answered, else the judge's own cut (the blend picked on val, 2026-11-11).

    python runs/training/three_class/jev_box.py [--check] --images DIR [--workers 6]
        -> [check_]jev.json {pid|j: noul}, [check_]signatures.json {pid: [j, ...]}
Runs on the Mac or the box (needs petey's jev_page for the API call and the key in ~/.config/petey/.env).
"""
import os, argparse, base64, concurrent.futures as cf, gzip, hashlib, io, json, sys, uuid
from pathlib import Path

HERE = Path(__file__).parent
T = HERE.parent
QUESTION = ("`page` is one page of a blank form; every fillable box is outlined in red with its number in a small red "
            "tag at its top-left, and `fields` gives each number's pixel box. Look at the box tagged `box.id`: is it "
            "the place where a person puts their handwritten signature?")
CRITERIA = {
    "true": "A person signs their name by hand in this box (a signature line or signature box).",
    "false": "Something else goes here: the date of signing, a printed or typed name, a title or position, initials, "
             "an address, phone or other information, even when the box sits next to a signature line or its caption "
             "mentions signing (\"Date of Signature\", \"Name of signer\", \"Title of person signing\").",
}
A, T_CUT, PER_REQUEST, LONG = 0.4, 0.45, 20, 1568


def page_job(item):
    from PIL import Image, ImageDraw
    row, ask, images = item
    img = Image.open(Path(images) / Path(row["img"]).name).convert("RGB")
    k = min(1.0, LONG / max(img.size))
    if k < 1.0:
        img = img.resize((round(img.width * k), round(img.height * k)))
    d = ImageDraw.Draw(img)
    items = []
    for j, ((x0, y0, x1, y1), _kind) in enumerate(row["boxes"]):
        r = [round(v * k) for v in (x0, y0, x1, y1)]
        d.rectangle(r, outline=(220, 0, 0), width=2)
        d.rectangle([r[0], r[1] - 12, r[0] + 8 + 7 * len(str(j + 1)), r[1]], fill=(220, 0, 0))
        d.text((r[0] + 2, r[1] - 12), str(j + 1), fill=(255, 255, 255))
        items.append({"id": str(j + 1), "pixel_box": r})
    buf = io.BytesIO(); img.save(buf, "PNG"); png = buf.getvalue()
    ref = f"page-{uuid.UUID(hashlib.md5(png).hexdigest())}"
    jobs = []
    for i in range(0, len(ask), PER_REQUEST):
        qs, names = {}, {}
        for j in ask[i:i + PER_REQUEST]:
            qs[f"b{j + 1}"] = {"type": "noul", "instructions": {"box": items[j], "question": QUESTION}, "criteria": CRITERIA}
            names[f"b{j + 1}"] = j
        body = {"model": None, "state": {"form": row["form"], "page_number": row["page"], "page": ref, "fields": items},
                "questions": qs}
        jobs.append((row["pid"], body, {ref: png}, names))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true"); ap.add_argument("--sample", action="store_true")
    ap.add_argument("--images", required=True)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--labels", default=None)
    ap.add_argument("--model", default=str(T.parent / "signature_judge_2026-11-11/model.json"), help="the judge (its cut)")
    a = ap.parse_args()
    from petey.validate.jev_page import MODEL, PRICE, _key, ask_split
    import httpx
    PRE = "check_" if a.check else "sample_" if a.sample else os.environ.get("PRE", "")
    ask = json.load(open(HERE / f"{PRE}ask.json"))
    src = Path(a.labels) if a.labels else T / ("v1" if a.check else "v2") / "labels/wild.jsonl"
    rows = {}
    for l in open(src):
        r = json.loads(l)
        if r["pid"] in ask:
            rows[r["pid"]] = r
    out_p = HERE / f"{PRE}jev.json"
    got = json.loads(out_p.read_text()) if out_p.exists() else {}
    todo = [(rows[p], [j for j in js if f"{p}|{j}" not in got], a.images) for p, js in ask.items() if p in rows]
    todo = [t for t in todo if t[1]]
    print(f"{len(todo)} pages, {sum(len(t[1]) for t in todo)} boxes to ask", flush=True)
    with cf.ProcessPoolExecutor(4) as ex:
        jobs = [j for js in ex.map(page_job, todo, chunksize=4) for j in js]
    for j in jobs:
        j[1]["model"] = MODEL
    tokens, errs = 0, 0
    with httpx.Client() as client, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(ask_split, client, _key(), j[1], j[2]): j for j in jobs}
        for i, f in enumerate(cf.as_completed(futs)):
            j = futs[f]
            try:
                res = f.result()
            except Exception as e:
                errs += 1; print("ERROR", j[0], repr(e)[:160], flush=True); continue
            tokens += (res.get("usage") or {}).get("input_tokens", 0)
            for qid, jj in j[3].items():
                v = ((res.get("answers") or {}).get(qid) or {}).get("noul")
                if v is not None:
                    got[f"{j[0]}|{jj}"] = v
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} requests, {tokens:,} tokens (~${tokens / 1e6 * PRICE:.2f})", flush=True)
                out_p.write_text(json.dumps(got))
    out_p.write_text(json.dumps(got))
    cut = json.load(open(a.model))["cut"]
    sig = {}
    for l in gzip.open(HERE / f"{PRE}judge.jsonl.gz", "rt"):
        r = json.loads(l)
        jv = got.get(f"{r['pid']}|{r['j']}")
        if ((A * r["p"] + (1 - A) * jv >= T_CUT) if jv is not None else r["p"] >= cut):
            sig.setdefault(r["pid"], []).append(r["j"])
    json.dump(sig, open(HERE / f"{PRE}signatures.json", "w"))
    print(f"done: {len(got)} Jev answers, {errs} errors, {tokens:,} tokens (~${tokens / 1e6 * PRICE:.2f}); "
          f"signatures {sum(len(v) for v in sig.values())} on {len(sig)} pages")
