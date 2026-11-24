"""Signature pass on the bulk pages, step 2: the candidates. Each bulk page rendered unpainted (widgets baked in, as the
build does, but none of FFDNet's areas painted: many missing signature lines sit under them), the manual-only detector
(build f3b20fb1 seed 1, gold labels alone) run on it on the M1's GPU, and its boxes kept where no publisher box is:
a box at least half inside a publisher box, or holding at least half of one, is a field the publisher drew. Kept from
score 0.1 (the judge and the check against validated forms decide what counts). Rendering in worker processes, the
model in the main one. Resumes from what candidates.jsonl holds.

    PYTHONPATH=<petey-dataset> ~/.venvs/commonforms/bin/python runs/training/signature_pass_2026-11-23/find.py
        [--jobs eval_jobs.jsonl --out eval_candidates.jsonl]   (the check set)
        -> candidates.jsonl {pid, boxes: [[x0, y0, x1, y1, score], ...]} (page points)
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).parent
CKPT = HERE.parents[0] / "remote_out" / "build_f3b20fb1" / "s1" / "checkpoint_best_total.pth"
SCALE, LOW, COVER = 2.0, 0.1, 0.5


def render(job):
    """(form, pdf, pages) -> [(pid, RGB bytes, (w, h), (x0, y0))], or an error string."""
    form, pdf, pages = job
    try:
        import pymupdf
        pymupdf.TOOLS.mupdf_display_errors(False)
        out = []
        with pymupdf.open(pdf) as doc:
            if any(True for p in doc for _ in p.widgets()) or any(True for p in doc for _ in p.annots()):
                doc.bake(annots=False, widgets=True)
                for p in doc:
                    for w in list(p.widgets()):
                        p.delete_widget(w)
                    for a in list(p.annots()):
                        p.delete_annot(a)
            for pg in pages:
                page = doc[pg - 1]
                pix = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), colorspace=pymupdf.csRGB, alpha=False)
                out.append((f"{form}__p{pg}", pix.samples, (pix.width, pix.height), (page.rect.x0, page.rect.y0)))
        return out
    except Exception as e:  # noqa: BLE001
        return f"{form}: {type(e).__name__}: {e}"


def covered(b, pub) -> bool:
    for p in pub:
        ix = max(0.0, min(b[2], p[2]) - max(b[0], p[0])); iy = max(0.0, min(b[3], p[3]) - max(b[1], p[1]))
        i = ix * iy
        if i and (i >= COVER * max(1e-6, (b[2] - b[0]) * (b[3] - b[1])) or i >= COVER * max(1e-6, (p[2] - p[0]) * (p[3] - p[1]))):
            return True
    return False


if __name__ == "__main__":
    from PIL import Image
    from rfdetr import RFDETRMedium
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", default="jobs.jsonl"); ap.add_argument("--out", default="candidates.jsonl")
    a = ap.parse_args()
    jobs = [json.loads(l) for l in (HERE / a.jobs).open()]
    out = HERE / a.out
    done = {json.loads(l)["pid"].rsplit("__p", 1)[0] for l in out.open()} if out.exists() else set()
    jobs = [j for j in jobs if j["form"] not in done]
    pub = {j["form"]: j["pub"] for j in jobs}
    model = RFDETRMedium(pretrain_weights=str(CKPT), num_classes=1, resolution=1120, device="mps")
    t0, n, errs = time.time(), 0, 0
    print(f"{len(jobs)} forms to do", flush=True)
    def bounded(pool, items, window=12):
        """pool.imap with at most `window` forms rendered ahead of the model (plain imap let the workers queue raw
        page images without limit, and the Mac ran out of memory 300 pages in, 2026-11-23)."""
        from collections import deque
        q, it = deque(), iter(items)
        for x in it:
            q.append(pool.apply_async(render, (x,)))
            if len(q) >= window:
                break
        while q:
            res = q.popleft().get()
            nxt = next(it, None)
            if nxt is not None:
                q.append(pool.apply_async(render, (nxt,)))
            yield res

    with Pool(4) as pool, out.open("a") as f, (HERE / "find_errors.log").open("a") as ef:
        for res in bounded(pool, [(j["form"], j["pdf"], j["pages"]) for j in jobs]):
            if isinstance(res, str):
                errs += 1; ef.write(res + "\n"); continue
            for pid, samples, (w, h), (ox, oy) in res:
                d = model.predict(Image.frombytes("RGB", (w, h), samples), threshold=LOW)
                form, pg = pid.rsplit("__p", 1)
                pb = pub[form].get(pg) or []
                boxes = []
                for b, c in zip(d.xyxy, d.confidence):
                    r = [round(float(b[0]) / SCALE + ox, 2), round(float(b[1]) / SCALE + oy, 2),
                         round(float(b[2]) / SCALE + ox, 2), round(float(b[3]) / SCALE + oy, 2)]
                    if not covered(r, pb):
                        boxes.append(r + [round(float(c), 4)])
                f.write(json.dumps({"pid": pid, "boxes": boxes}) + "\n")
                n += 1
                if n % 500 == 0:
                    f.flush()
                    el = time.time() - t0
                    print(f"{n} pages, {el / n:.2f} s a page, {errs} form errors", flush=True)
    print(f"done: {n} pages in {(time.time() - t0) / 60:.0f} min, {errs} form errors", flush=True)
