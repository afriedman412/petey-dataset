"""The leakage check for a train / test split (petey_dataset/leakage.py has the measures; the write-up is
petey/docs/RESULTS_LEAKAGE_2026-11-10.md). Three steps, each cached under runs/leakage/cache so a rerun only does
new or changed pages:

    pages    every validated form's pages with fields, sides or not (a new form's pages are what the side assigner's
             copy check reads, petey_dataset.split): fields (box scaled 0..1, kind) from the current blueprint (the
             key builder's reader), printed words, the formatting fingerprint (fonts, rules, colours, margins), the
             page image (the training export's rendering: widgets baked, 144 dpi; the export's JPEG reused when
             there is one) and its ink by strip                                             -> cache/pages.json
    embed    SSCD vectors (whole page + five strips) for pages without one, and for fake revisions of a sample of
             val / test pages (the calibration). Needs torch: run with ~/.venvs/commonforms/bin/python, or install
             petey-dataset's `embed` extra                                                  -> cache/sscd.npz, sscd_fakes.npz
    check    every val / test page against every training page by wording, SSCD and LTSim (pages with
             LTSIM_MIN_FIELDS fields or more on both sides, 2026-11-22), and by formatting
             (information only, no bar); the fake-revision calibration, the unrelated-forms baseline and the
             formatting calibration (siblings / same format group / unrelated); a report with review-page links
             -> runs/leakage/<split>_<date>/.  Exits 1 when a page crosses a bar or a split page has no SSCD vector yet.

Sides: the split file's (default runs/benchmark/split.json, petey_dataset.split; split v2's older shape is read too);
validated forms not in it count as train
when they are scraped (wild__, safe__), as the training export does, else they are left out.

    venv/bin/python scripts/leakage.py pages
    ~/.venvs/commonforms/bin/python scripts/leakage.py embed
    venv/bin/python scripts/leakage.py check
"""
from __future__ import annotations

import argparse, datetime, json, random, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import petey_dataset as D  # noqa: E402
from petey_dataset import leakage as LK  # noqa: E402
from petey_dataset import split as SP  # noqa: E402

OUT = D.RUNS / "leakage"
CACHE = OUT / "cache"
SPLIT = SP.FILE
EXPORT = D.RUNS / "training/v1"          # the training export's JPEGs, reused when present
SCALE = 144 / 72
SSCD_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
SSCD_PATH = Path.home() / ".cache/sscd/sscd_disc_mixup.torchscript.pt"
WHOLE, STRIP = (288, 372), (668, 288)     # SSCD input (w, h): a letter page, a third of one
FAKE_SAMPLE = 200
REVIEW = "http://localhost:5005/#review"


def link(pid: str) -> str:
    form, pg = pid.rsplit("__p", 1)
    return f"[{form} p{pg}]({REVIEW}/{form}/p{pg})"


def sides(split_path: Path) -> dict[str, str]:
    d = json.load(split_path.open())
    return {f: r["side"] for f, r in d["forms"].items()} if "forms" in d else d["split"]


def groups(split_path: Path) -> dict[str, str]:
    """Form -> format group, when the split file records one."""
    d = json.load(split_path.open())
    return {f: r.get("group") for f, r in d["forms"].items()} if "forms" in d else d.get("group", {})


def side_of(bid: str, split: dict) -> str | None:
    return split.get(bid) or ("train" if bid.startswith(("wild__", "safe__")) else None)


# ---- pages ----

def validated_forms() -> dict[str, Path]:
    """Every validated form (structure stamp, or every field checked): the training export's rule
    (runs/training/export.py validated_forms)."""
    out = {}
    for bid, p in D.blueprint_paths().items():
        if bid.split("__", 1)[0] == "old":
            continue
        try:
            v = D.load_verdicts(bid); bp = D.load(p); ck = D.checked(v, p, bp)
            if D.structure(v, p) or (ck and ck.get("validated")):
                out[bid] = p
        except Exception:
            continue
    return out


def _bake(doc):
    if any(True for p in doc for _ in p.widgets()) or any(True for p in doc for _ in p.annots()):
        doc.bake(annots=False, widgets=True)


def _form_pages(job):
    """One form -> {pid: record}, or an error string."""
    bid, p, stamp, ignored = job
    import pymupdf
    from PIL import Image
    from petey_dataset.benchmark import key as K
    pymupdf.TOOLS.mupdf_display_errors(False)
    try:
        bp = D.load(p); blank = D.resolve_blank(bp)
        if not blank:
            return bid, "no blank"
        keys = K.page_keys(bp)
        doc = pymupdf.open(str(blank)); out = {}
        texts = {i + 1: doc[i].get_text() for i in range(len(doc))}
        _bake(doc)
        for pg in range(1, len(doc) + 1):
            pid = f"{bid}__p{pg}"
            fs = keys.get(pg, {}).get("fields", [])
            if not fs or pid in ignored:
                continue
            page = doc[pg - 1]; r = page.rect; w, h = r.width or 612, r.height or 792
            img = next((q for q in (EXPORT / "images/ours" / f"{pid}.jpg", EXPORT / "key_pages" / f"{pid}.jpg")
                        if q.exists()), None)
            if img is None:
                img = CACHE / "images" / f"{pid}.jpg"
                img.parent.mkdir(parents=True, exist_ok=True)
                pix = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), colorspace=pymupdf.csRGB, alpha=False)
                img.write_bytes(pix.tobytes("jpeg", jpg_quality=85))
            gray = np.asarray(Image.open(img).convert("L"))
            out[pid] = {"form": bid, "page": pg, "stamp": stamp, "img": str(img), "img_stamp": img.stat().st_mtime_ns,
                        "fields": [[round((f["rect"][0] - r.x0) / w, 4), round((f["rect"][1] - r.y0) / h, 4),
                                    round((f["rect"][2] - r.x0) / w, 4), round((f["rect"][3] - r.y0) / h, 4), f["kind"]]
                                   for f in fs],
                        "vocab": LK.vocab(texts[pg]), "ink": [round(x, 5) for x in LK.ink_by_strip(gray)],
                        "fmt": LK.page_formatting(page)}
        doc.close()
        return bid, out
    except Exception as e:  # noqa
        return bid, f"{type(e).__name__}: {e}"


def load_pages() -> dict:
    f = CACHE / "pages.json"
    return json.load(f.open()) if f.exists() else {}


def cmd_pages(a):
    from petey_dataset import ignored_pages
    split = sides(a.split)
    cache = load_pages()
    by_form = {}
    for pid, r in cache.items():
        by_form.setdefault(r["form"], {})[pid] = r
    forms = validated_forms()
    ignored = set(ignored_pages.load())
    jobs = []
    for bid, p in sorted(forms.items()):
        st = p.stat(); stamp = f"{st.st_mtime_ns}:{st.st_size}"
        old = by_form.get(bid)
        if old and all(r["stamp"] == stamp and "fmt" in r for r in old.values()):
            continue
        jobs.append((bid, p, stamp, ignored))
    print(f"{len(forms)} validated forms ({sum(1 for b in forms if side_of(b, split))} with a side); "
          f"{len(jobs)} new or changed", flush=True)
    t = time.time(); errors = {}
    keep = {pid: r for pid, r in cache.items() if r["form"] in forms and r["form"] not in {j[0] for j in jobs}}
    with Pool(a.workers) as pool:
        for n, (bid, res) in enumerate(pool.imap_unordered(_form_pages, jobs, chunksize=2)):
            if isinstance(res, str):
                errors[bid] = res
            else:
                keep.update(res)
            if n % 200 == 0:
                print(f"  {n}/{len(jobs)} forms {time.time() - t:.0f}s", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    json.dump(keep, (CACHE / "pages.json").open("w"))
    print(f"{len(keep)} pages cached; {len(errors)} forms failed", dict(list(errors.items())[:5]))


# ---- embed (torch) ----

def _sscd():
    import torch
    if not SSCD_PATH.exists():
        import urllib.request
        SSCD_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SSCD_URL, SSCD_PATH)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.jit.load(str(SSCD_PATH)).eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def tens(im, size):
        t = torch.from_numpy(np.asarray(im.resize(size), np.float32) / 255).permute(2, 0, 1)
        return (t - mean) / std

    @torch.no_grad()
    def embed(images):
        """[whole, five strips] a page, unit length; batches of 8 pages (32 thrashed the M1's memory)."""
        out = []
        for i in range(0, len(images), 8):
            ims = [im.convert("RGB") for im in images[i:i + 8]]
            strips = [im.crop((0, int(a * im.size[1]), im.size[0], int(b * im.size[1]))) for im in ims for a, b in LK.BANDS]
            w = model(torch.stack([tens(im, WHOLE) for im in ims]).to(dev)).cpu().numpy()
            s = model(torch.stack([tens(x, STRIP) for x in strips]).to(dev)).cpu().numpy()
            v = np.concatenate([w[:, None], s.reshape(len(ims), 5, -1)], 1)
            out.append(v / np.linalg.norm(v, axis=-1, keepdims=True))
        return np.concatenate(out) if out else np.zeros((0, 6, 512), np.float32)
    return embed


def load_vectors() -> tuple[dict, np.ndarray]:
    f = CACHE / "sscd.npz"
    if not f.exists():
        return {}, np.zeros((0, 6, 512), np.float32)
    z = np.load(f, allow_pickle=False)
    return {(pid, int(st)): i for i, (pid, st) in enumerate(zip(z["ids"], z["stamps"]))}, z["vecs"]


def fake_sample(pages: dict, split: dict) -> list[str]:
    q = sorted(p for p, r in pages.items() if side_of(r["form"], split) in ("val", "test"))
    return sorted(random.Random(11).sample(q, min(FAKE_SAMPLE, len(q))))


def cmd_embed(a):
    from PIL import Image
    pages = load_pages(); split = sides(a.split)
    idx, vecs = load_vectors()
    have = {pid: (st, i) for (pid, st), i in idx.items()}
    todo = [pid for pid, r in pages.items() if have.get(pid, (None,))[0] != r["img_stamp"]]
    print(f"{len(pages)} pages; {len(todo)} need SSCD vectors", flush=True)
    embed = _sscd(); t = time.time()
    new = []
    for s in range(0, len(todo), 200):
        new.append(embed([Image.open(pages[p]["img"]) for p in todo[s:s + 200]]))
        print(f"  {min(s + 200, len(todo))}/{len(todo)} {time.time() - t:.0f}s", flush=True)
    keep = [pid for pid in pages if pid not in todo and pid in have]
    ids = keep + todo
    V = np.concatenate([vecs[[have[p][1] for p in keep]] if keep else np.zeros((0, 6, 512), np.float32)] + new)
    np.savez(CACHE / "sscd.npz", ids=np.array(ids), stamps=np.array([pages[p]["img_stamp"] for p in ids], np.int64), vecs=V.astype(np.float32))
    sample = fake_sample(pages, split)
    f = CACHE / "sscd_fakes.npz"
    if f.exists() and list(np.load(f)["ids"]) == sample and not set(sample) & set(todo):
        print("fake revisions: cached"); return
    t = time.time(); F = {k: [] for k in ("shift", "header", "shrink", "jpeg")}
    for s in range(0, len(sample), 16):
        fk = [LK.image_fakes(Image.open(pages[p]["img"]).convert("RGB")) for p in sample[s:s + 16]]
        for k in F:
            F[k].append(embed([x[k] for x in fk]))
    np.savez(f, ids=np.array(sample), **{k: np.concatenate(v) for k, v in F.items()})
    print(f"fake revisions of {len(sample)} pages {time.time() - t:.0f}s")


# ---- check ----

def cmd_check(a):
    split = sides(a.split); pages = load_pages()
    idx, V = load_vectors()
    vec_of = {pid: V[i] for (pid, st), i in idx.items() if pid in pages and pages[pid]["img_stamp"] == st}
    train = sorted(p for p, r in pages.items() if side_of(r["form"], split) == "train")
    query = sorted(p for p, r in pages.items() if side_of(r["form"], split) in ("val", "test"))
    missing = [p for p in train + query if p not in vec_of]
    print(f"{len(train)} training pages, {len(query)} val / test pages; {len(missing)} without an SSCD vector", flush=True)
    t = time.time()
    # wording
    X = LK.wording_vectors([pages[p]["vocab"] for p in train + query])
    wb, wa = LK.best_sparse(X[len(train):], X[:len(train)])
    # SSCD (pages with vectors)
    tv = [p for p in train if p in vec_of]; qv = [p for p in query if p in vec_of]
    T = np.stack([vec_of[p] for p in tv]) if tv else np.zeros((0, 6, 512), np.float32)
    Q = np.stack([vec_of[p] for p in qv]) if qv else np.zeros((0, 6, 512), np.float32)
    ink = lambda ps: np.array([[x >= LK.INK_MIN for x in pages[p]["ink"]] for p in ps]).reshape(-1, 5)
    sb, sa = LK.best_dense(Q[:, 0], T[:, 0]) if len(Q) and len(T) else (np.zeros(0), np.zeros(0, int))
    xb, xa = LK.best_strips(Q, T, ink(qv), ink(tv)) if len(Q) and len(T) else (np.zeros(0), np.zeros(0, int))
    sscd = {p: (float(sb[i]), tv[sa[i]], float(xb[i]), tv[xa[i]]) for i, p in enumerate(qv)}
    print(f"wording + SSCD {time.time() - t:.0f}s; LTSim, every val / test page against every training page ...", flush=True)
    fa = lambda p: LK.field_array(pages[p]["fields"])
    big = lambda p: len(pages[p]["fields"]) >= LK.LTSIM_MIN_FIELDS      # LTSim only between pages this full
    ltrain, lquery = [p for p in train if big(p)], [p for p in query if big(p)]
    lb_, la_ = LK.best_ltsim([fa(p) for p in lquery], [fa(p) for p in ltrain], a.workers)
    lt = {p: (float(lb_[i]), ltrain[la_[i]]) for i, p in enumerate(lquery)} if ltrain else {}
    print(f"LTSim {time.time() - t:.0f}s", flush=True)
    # formatting (information only, no bar)
    allp = train + query
    FM = LK.Formatting([pages[p]["fmt"] for p in allp])
    fb, fa_ = FM.best(range(len(train), len(allp)), range(len(train)))
    rows = []
    for i, p in enumerate(query):
        s = sscd.get(p)
        rows.append({"page": p, "side": side_of(pages[p]["form"], split),
                     "wording": round(float(wb[i]), 4), "wording_nn": train[wa[i]],
                     "sscd": round(s[0], 4) if s else None, "sscd_nn": s[1] if s else None,
                     "strips": round(s[2], 4) if s and s[2] >= 0 else None, "strips_nn": s[3] if s else None,
                     "ltsim": round(lt[p][0], 4) if p in lt else None, "ltsim_nn": lt[p][1] if p in lt else None,
                     "formatting": round(float(fb[i]), 4), "formatting_nn": train[fa_[i]]})
    fails = LK.failures(rows)
    strips_listed = sorted([r for r in rows if r["strips"] is not None and r["strips"] >= LK.STRIP_LIST], key=lambda r: -r["strips"])

    # calibration: fake revisions, and unrelated forms
    cal = {"sscd_whole": {}, "sscd_strips": {}, "ltsim": {}, "unrelated": {}, "formatting": {}}
    grp = groups(a.split)
    for name, prs in LK.formatting_pairs([pages[p]["form"] for p in allp], [grp.get(pages[p]["form"]) for p in allp],
                                         random.Random(13)).items():
        cal["formatting"][name] = LK.percentiles(FM.sim([x for x, _ in prs], [y for _, y in prs]), (10, 50, 90)) if prs else None
    fz = CACHE / "sscd_fakes.npz"
    if fz.exists():
        z = np.load(fz); ids = [str(x) for x in z["ids"]]
        ok = [i for i, p in enumerate(ids) if p in vec_of]
        O = np.stack([vec_of[ids[i]] for i in ok]) if ok else None
        io_ = ink([ids[i] for i in ok]) if ok else None
        for k in ("shift", "header", "shrink", "jpeg"):
            if O is None:
                break
            Fk = z[k][ok]
            cal["sscd_whole"][k] = LK.percentiles((Fk[:, 0] * O[:, 0]).sum(-1))
            cal["sscd_strips"][k] = LK.percentiles([LK.strip_scores(Fk[i:i + 1], O[i:i + 1], io_[i:i + 1], io_[i:i + 1])[0, 0]
                                                    for i in range(len(ok))])
    rng = random.Random(7); samp = [p for p in fake_sample(pages, split) if big(p)]
    fk = {}
    for p in samp:
        for k, fl in LK.field_fakes(pages[p]["fields"], rng).items():
            fk.setdefault(k, []).append(LK.ltsim(LK.field_array(fl), fa(p)))
    cal["ltsim"] = {k: LK.percentiles(v) for k, v in fk.items()}
    # unrelated: a sample of val / test pages against the val / test pages of other forms
    us = random.Random(5).sample(query, min(300, len(query)))
    other = lambda p, only_big=False: [q for q in query if pages[q]["form"] != pages[p]["form"] and (big(q) or not only_big)]
    qi = {p: i for i, p in enumerate(query)}; Xq = X[len(train):]
    uw, us_, ul = [], [], []
    for p in us:
        o = other(p)
        uw.append(float((Xq[qi[p]] @ Xq[[qi[q] for q in o]].T).toarray().max()))
        if p in vec_of:
            us_.append(float(max(vec_of[p][0] @ vec_of[q][0] for q in o if q in vec_of)))
    for p in [p for p in us if big(p)][:100]:            # LTSim is the slow one: 100 pages are enough for a baseline
        ul.append(float(LK.best_ltsim([fa(p)], [fa(q) for q in other(p, True)], 1)[0][0]))
    q5 = (50, 90, 95, 99, 100)
    cal["unrelated"] = {"wording": LK.percentiles(uw, q5), "sscd_whole": LK.percentiles(us_, q5),
                        "ltsim": LK.percentiles(ul, q5)}

    name = f"{a.split.parent.name}_{a.split.stem}_{datetime.date.today().isoformat()}"
    d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    json.dump({"split": str(a.split), "bars": {"wording": LK.BAR_WORDING, "sscd": LK.BAR_SSCD, "ltsim": LK.BAR_LTSIM,
                                               "ltsim_min_fields": LK.LTSIM_MIN_FIELDS,
                                               "strips_listed": LK.STRIP_LIST, "formatting": None},
               "n_train": len(train), "n_query": len(query), "missing_vectors": missing, "failures": fails,
               "strips_listed": strips_listed, "calibration": cal, "rows": rows}, (d / "report.json").open("w"), indent=1)
    (d / "report.md").write_text(report_md(a.split, train, query, rows, fails, strips_listed, missing, cal))
    print(f"\nreport: {d / 'report.md'}")
    print(f"{len(fails)} pages over a bar; {len(strips_listed)} strip matches listed; {len(missing)} pages without a vector")
    return 1 if fails or missing else 0


def report_md(split_path, train, query, rows, fails, strips, missing, cal) -> str:
    def best(m):
        v = [r[m] for r in rows if r[m] is not None]
        return f"{max(v):.3f}" if v else "n/a"
    L = [f"# Leakage check, {split_path.parent.name}/{split_path.name}, {datetime.date.today().isoformat()}", "",
         f"{len(query)} val / test pages against {len(train)} training pages. "
         f"**{'FAIL' if fails or missing else 'PASS'}**: {len(fails)} pages over a bar, {len(missing)} pages without an SSCD vector.",
         "", "| measure | bar | closest val / test page to any training page |", "|---|---|---|",
         f"| wording (TF-IDF cosine) | {LK.BAR_WORDING} | {best('wording')} |",
         f"| SSCD, whole page | {LK.BAR_SSCD} | {best('sscd')} |",
         f"| SSCD, strips (listed, never failed) | {LK.STRIP_LIST} | {best('strips')} |",
         f"| LTSim (fields; pages with {LK.LTSIM_MIN_FIELDS}+ fields) | {LK.BAR_LTSIM} | {best('ltsim')} |",
         f"| formatting (house style; information only) | none | {best('formatting')} |", ""]
    if fails:
        L += ["## Over a bar", "", "| page | side | failed | wording | SSCD | LTSim | closest training page (per measure) |", "|---|---|---|---|---|---|---|"]
        for r in sorted(fails, key=lambda r: -max(r[m] or 0 for m in ("wording", "sscd", "ltsim"))):
            nn = ", ".join(sorted({link(r[m + "_nn"]) for m in r["failed"] if r.get(m + "_nn")}))
            L.append(f"| {link(r['page'])} | {r['side']} | {', '.join(r['failed'])} | {r['wording']:.3f} | "
                     f"{r['sscd'] if r['sscd'] is not None else 'n/a'} | "
                     f"{format(r['ltsim'], '.3f') if r['ltsim'] is not None else 'n/a'} | {nn} |")
        L.append("")
    if strips:
        L += ["## Strip matches (check by eye: generic pages of empty fields also score high)", "",
              "| page | strips | whole page | closest training page |", "|---|---|---|---|"]
        L += [f"| {link(r['page'])} | {r['strips']:.3f} | {r['sscd']:.3f} | {link(r['strips_nn'])} |" for r in strips[:50]]
        L.append("")
    if missing:
        L += ["## Pages without an SSCD vector (run the embed step)", "", ", ".join(missing[:50]) + (" ..." if len(missing) > 50 else ""), ""]
    L += ["## Calibration", "", "Fake revisions against their original (percentiles 1 / 5 / 25 / 50: what a copy scores):", ""]
    for m, lab in (("sscd_whole", "SSCD whole page"), ("sscd_strips", "SSCD strips"), ("ltsim", "LTSim")):
        for k, v in cal[m].items():
            L.append(f"- {lab}, {k}: {v}")
    L += ["", "Unrelated forms: each sampled val / test page's closest page on another form (percentiles 50 / 90 / 95 / 99 / max):", ""]
    for k, v in cal["unrelated"].items():
        L.append(f"- {k}: {v}")
    L += ["", "Formatting, what pairs of each kind score (percentiles 10 / 50 / 90; a style measure, not a copy test):", ""]
    for k, v in cal.get("formatting", {}).items():
        L.append(f"- {k}: {v}")
    if rows:
        top = sorted((r for r in rows if r.get("formatting") is not None), key=lambda r: -r["formatting"])[:15]
        L += ["", "Closest val / test to training pages by formatting (information only):", "",
              "| page | formatting | SSCD | wording | closest training page |", "|---|---|---|---|---|"]
        L += [f"| {link(r['page'])} | {r['formatting']:.3f} | {r['sscd'] if r['sscd'] is not None else 'n/a'} | "
              f"{r['wording']:.3f} | {link(r['formatting_nn'])} |" for r in top]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["pages", "embed", "check"])
    ap.add_argument("--split", type=Path, default=SPLIT)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    sys.exit({"pages": cmd_pages, "embed": cmd_embed, "check": cmd_check}[a.step](a) or 0)
