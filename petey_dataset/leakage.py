"""The leakage check between the sides of a train / test split: is any val or test page a copy of a training page?
Three measures, none using any model's scores (petey/docs/RESULTS_LEAKAGE_2026-11-10.md):

    wording   TF-IDF cosine of the pages' printed words (a word once a page, IDF-weighted)             BAR_WORDING
    sscd      SSCD copy-detection vectors (Pizzi et al., CVPR 2022) of the page image, cosine          BAR_SSCD
              plus five overlapping horizontal strips (a page alike but for its header still matches), near-blank
              strips skipped; strips false-alarm on generic pages (a page of empty fields), so they are listed
              above STRIP_LIST, never failed
    ltsim     LTSim (Otani et al. 2024): the page's fields (box scaled 0..1, kind) matched by optimal transport,
              element cost 1 - (delta_bbox + delta_label) / 2, delta_bbox = (1 + GIoU) / 2; score exp(-EMD),
              about 0.37 (nothing alike) to 1; blind to shifted or rescaled copies, which SSCD catches  BAR_LTSIM
    formatting  INFORMATION ONLY, no bar: the page's house style, read from the blank page (fonts by family, size and
              weight; rule widths; colours and shading; paper, margins, densities), FMT_WEIGHTS blend of the four
              blocks. A style measure, not a copy test: unrelated office forms in one font score 1.0 on typography
              (runs/leakage/formatting_2026-11-11/report.md). Reported beside the three so how the measures combine
              can be decided later.

The bars come from fake revisions of real pages (`field_fakes`, `image_fakes`): what a lightly edited copy scores,
against what unrelated forms score. Every check run recomputes that calibration so the bars can be re-read.

Numpy and POT only; the page cache, rendering and the SSCD model live in scripts/leakage.py.
"""
from __future__ import annotations

import io
import re
from multiprocessing import Pool
from typing import Optional

import numpy as np

BAR_WORDING = 0.6
BAR_SSCD = 0.8
BAR_LTSIM = 0.9          # 2026-11-10 plan, built 2026-11-22: and only between pages with LTSIM_MIN_FIELDS or more each
LTSIM_MIN_FIELDS = 5
STRIP_LIST = 0.95
BANDS = [(0, 1 / 3), (1 / 6, 1 / 2), (1 / 3, 2 / 3), (1 / 2, 5 / 6), (2 / 3, 1)]
INK_MIN = 0.005      # a strip with less ink than this (share of dark pixels) is blank
INKED_MIN = 2        # a page needs this many inked strips for a strip score
TOKEN = re.compile(r"[a-z0-9]+")


# ---- wording ----

def vocab(text: str) -> list[str]:
    """A page's words, once each: lowercase, two letters or more, no bare numbers."""
    return sorted({w for w in TOKEN.findall(text.lower()) if len(w) >= 2 and not w.isdigit()})


def wording_vectors(docs: list[list[str]]):
    """Unit TF-IDF rows (scipy sparse), IDF over `docs` themselves. A page with no words is a zero row."""
    from scipy import sparse
    widx, rr, cc = {}, [], []
    for i, voc in enumerate(docs):
        for w in set(voc):
            rr.append(i); cc.append(widx.setdefault(w, len(widx)))
    n = len(docs)
    X = sparse.csr_matrix((np.ones(len(rr), np.float32), (rr, cc)), shape=(n, max(len(widx), 1)))
    df = np.asarray(X.sum(0)).ravel()
    X = X @ sparse.diags(np.log(n / np.maximum(df, 1)).astype(np.float32))
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    return (sparse.diags(1 / np.where(norm > 0, norm, 1)) @ X).tocsr()


def best_sparse(Q, T, chunk: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Each row of Q: its best cosine against the rows of T, and which row."""
    best, arg = np.zeros(Q.shape[0], np.float32), np.zeros(Q.shape[0], int)
    TT = T.T.tocsc()
    for s in range(0, Q.shape[0], chunk):
        S = (Q[s:s + chunk] @ TT).toarray()
        arg[s:s + chunk] = S.argmax(1); best[s:s + chunk] = S.max(1)
    return best, arg


# ---- SSCD scores (vectors made in scripts/leakage.py: [whole page, five strips], unit length) ----

def ink_by_strip(gray: np.ndarray) -> list[float]:
    """Share of dark pixels (under 200 of 255) in each of BANDS, from a greyscale page."""
    a = gray < 200; h = a.shape[0]
    return [float(a[int(x * h):int(y * h)].mean()) if int(y * h) > int(x * h) else 0.0 for x, y in BANDS]


def best_dense(Q: np.ndarray, T: np.ndarray, chunk: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    best, arg = np.zeros(len(Q), np.float32), np.zeros(len(Q), int)
    for s in range(0, len(Q), chunk):
        S = Q[s:s + chunk] @ T.T
        arg[s:s + chunk] = S.argmax(1); best[s:s + chunk] = S.max(1)
    return best, arg


def strip_scores(A: np.ndarray, B: np.ndarray, ia: np.ndarray, ib: np.ndarray, chunk: int = 64) -> np.ndarray:
    """A (n, 6, d), B (m, 6, d) page vectors; ia, ib (n, 5), (m, 5) inked-strip masks. (n, m): for each of A's inked
    strips its best cosine among B's inked strips, then the median over A's. NaN where A has under INKED_MIN inked
    strips or B has none."""
    out = np.full((len(A), len(B)), np.nan, np.float32)
    Bs = B[:, 1:].reshape(-1, B.shape[-1])
    bpen = np.where(ib.reshape(-1), 0, -9).astype(np.float32)
    for s in range(0, len(A), chunk):
        a, m = A[s:s + chunk, 1:], ia[s:s + chunk]
        C = ((a.reshape(-1, a.shape[-1]) @ Bs.T) + bpen).reshape(len(a), 5, len(B), 5).max(-1)
        C[C < -1] = np.nan
        C[~m] = np.nan
        ok = m.sum(1) >= INKED_MIN
        med = np.full((len(a), len(B)), np.nan, np.float32)
        if ok.any():
            Cs = np.sort(np.where(np.isnan(C[ok]), np.inf, C[ok]), axis=1)     # nan last
            k = np.isfinite(Cs).sum(1)                                           # inked, matchable strips
            lo = np.take_along_axis(Cs, np.clip((k - 1) // 2, 0, 4)[:, None], 1)[:, 0]
            hi = np.take_along_axis(Cs, np.clip(k // 2, 0, 4)[:, None], 1)[:, 0]
            v = (lo + hi) / 2
            v[k == 0] = np.nan
            med[ok] = v
        out[s:s + chunk] = med
    return out


def best_strips(Q, T, iq, it) -> tuple[np.ndarray, np.ndarray]:
    S = np.nan_to_num(strip_scores(Q, T, iq, it), nan=-1)
    return S.max(1), S.argmax(1)


# ---- LTSim ----

def field_array(fields: list) -> tuple[np.ndarray, np.ndarray]:
    """[(x0, y0, x1, y1, label)] with boxes scaled 0..1 -> (boxes (n, 4), labels (n,))."""
    return (np.array([f[:4] for f in fields], np.float64).reshape(-1, 4), np.array([str(f[4]) for f in fields]))


def emd(a, b) -> float:
    """LTSim's EMD between two field arrays (balanced transport, uniform weights), 0 (same) to 1."""
    import ot
    (A, la), (B, lb) = a, b
    inter = (np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
             * np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None))
    aa = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    union = aa[:, None] + ab[None, :] - inter
    hull = ((np.maximum(A[:, None, 2], B[None, :, 2]) - np.minimum(A[:, None, 0], B[None, :, 0]))
            * (np.maximum(A[:, None, 3], B[None, :, 3]) - np.minimum(A[:, None, 1], B[None, :, 1])))
    giou = inter / (union + 1e-12) - (hull - union) / (hull + 1e-12)
    M = 1 - ((1 + giou) / 2 + (la[:, None] == lb[None, :])) / 2
    return float(ot.emd2(np.full(len(A), 1 / len(A)), np.full(len(B), 1 / len(B)), M))


def ltsim(a, b) -> float:
    return float(np.exp(-emd(a, b)))


_LIB: list = []


def _init(lib):
    global _LIB
    _LIB = lib


def _best_one(q):
    best, arg = -1.0, -1
    for j, b in enumerate(_LIB):
        s = ltsim(q, b)
        if s > best:
            best, arg = s, j
    return best, arg


def best_ltsim(queries: list, library: list, workers: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Each query field array against every library one (exhaustive: shortlists missed matches)."""
    if workers <= 1:
        _init(library)
        res = [_best_one(q) for q in queries]
    else:
        with Pool(workers, initializer=_init, initargs=(library,)) as pool:
            res = pool.map(_best_one, queries, chunksize=4)
    return np.array([r[0] for r in res], np.float32), np.array([r[1] for r in res], int)


# ---- formatting (information only) ----

FMT_WEIGHTS = {"typography": 0.45, "rules": 0.25, "palette": 0.10, "geometry": 0.20}
FAMILIES = ["helvetica", "arial", "times", "calibri", "cambria", "garamond", "myriad", "frutiger", "univers", "verdana",
            "tahoma", "courier", "georgia", "futura", "gill", "optima", "segoe", "franklin", "century", "antiqua",
            "palatino", "minion", "interstate", "trebuchet", "lucida", "aptos", "roboto", "opensans", "open sans",
            "lato", "source", "proxima", "avenir", "dejavu", "liberation", "nimbus", "swiss", "dutch", "arimo",
            "tinos", "gotham", "bookman", "baskerville", "akzidenz", "officina", "meta", "rotis", "corbel", "candara",
            "constantia", "consolas", "ocr", "barcode", "code39", "free3of9"]
DINGBAT = re.compile(r"zapf|dingbat|wingding|webding|symbol|msam|marlett", re.I)
PAPERS = ["letter", "legal", "A4", "other"]
TEXT_COLOURS, STROKE_COLOURS, SHADES = ("black", "grey", "colour"), ("grey", "colour"), ("light", "mid", "dark", "colour")


def font_family(name: str) -> str:
    """A PDF font name -> its family (subset prefix and foundry variants dropped), as the 11-08 style pass read them."""
    n = re.sub(r"^[A-Z]{6}\+", "", name or "").lower().replace(" ", "")
    for f in FAMILIES:
        if f.replace(" ", "") in n:
            return {"swiss": "helvetica", "arimo": "arial", "liberation": "arial", "nimbus": "helvetica",
                    "dutch": "times", "tinos": "times", "opensans": "open sans"}.get(f, f)
    if DINGBAT.search(n):
        return "dingbat"
    return re.split(r"[-,]", n)[0][:20] or "?"


def _shade(c) -> Optional[str]:
    if c is None:
        return None
    if max(c) - min(c) >= 0.08:
        return "colour"
    g = sum(c) / 3
    return "white" if g > 0.97 else "light" if g > 0.75 else "mid" if g > 0.35 else "dark"


def page_formatting(page) -> dict:
    """A page's formatting fingerprint from a pymupdf page (widgets baked first, so a flattened form counts its boxes):
    typo {family|size|style: characters}, tcol {text colour: characters}, rules {width|h/v(d)ashed: length},
    scol {stroke colour: drawings}, fills {shade: page area}, geom [paper, landscape, left, right, top, bottom text
    margin (share of the page, to 0.5), text density, rule density]."""
    W, H = page.rect.width or 612, page.rect.height or 792
    typo, tcol = {}, {}
    chars, x0, y0, x1, y1 = 0, W, H, 0, 0
    for b in page.get_text("dict").get("blocks", []):
        if b.get("type") != 0:
            continue
        for ln in b.get("lines", []):
            for sp in ln.get("spans", []):
                t = sp["text"].strip(); n = len(t)
                if not n:
                    continue
                fn = sp["font"].lower()
                style = ("b" if (sp["flags"] & 16 or re.search(r"bold|black|heavy", fn)) else "") + \
                        ("i" if (sp["flags"] & 2 or re.search(r"italic|oblique", fn)) else "")
                k = f"{font_family(sp['font'])}|{round(sp['size'] * 2) / 2:g}|{style}"
                typo[k] = typo.get(k, 0) + n; chars += n
                c = sp.get("color", 0); r, g, bl = (c >> 16) & 255, (c >> 8) & 255, c & 255
                tc = "black" if max(r, g, bl) < 60 else "grey" if max(r, g, bl) - min(r, g, bl) < 20 else "colour"
                tcol[tc] = tcol.get(tc, 0) + n
                bb = sp["bbox"]; x0, y0, x1, y1 = min(x0, bb[0]), min(y0, bb[1]), max(x1, bb[2]), max(y1, bb[3])
    rules, scol, fills = {}, {}, {}
    n_segs = 0

    def add(d, k, v):
        d[k] = d.get(k, 0) + v
    for d in page.get_drawings():
        w = d.get("width") or 0
        wb = f"{min(round(w * 4) / 4, 3):g}"
        dashed = "d" if (d.get("dashes") or "[] 0") not in ("[] 0", "") else ""
        stroked = d.get("type") in ("s", "fs")
        if stroked and d.get("color") is not None:
            add(scol, "colour" if _shade(d["color"]) == "colour" else "grey", 1)
        fi = d.get("fill")
        if fi is not None and d.get("type") in ("f", "fs") and _shade(fi) != "white":
            r = d["rect"]; add(fills, _shade(fi), max(r.width, 0) * max(r.height, 0) / (W * H))
        for it in d["items"]:
            if it[0] == "l":
                p, q = it[1], it[2]
                if abs(p.y - q.y) < 0.6:
                    add(rules, f"{wb}|h{dashed}", abs(q.x - p.x)); n_segs += 1
                elif abs(p.x - q.x) < 0.6:
                    add(rules, f"{wb}|v{dashed}", abs(q.y - p.y)); n_segs += 1
                else:
                    add(rules, f"{wb}|o", ((q.x - p.x) ** 2 + (q.y - p.y) ** 2) ** 0.5)
            elif it[0] == "re":
                r = it[1]
                if r.height < 1.6 and r.width > 3:                       # a thin filled rectangle drawn as a rule
                    add(rules, f"{min(round(r.height * 4) / 4, 3):g}|h", r.width); n_segs += 1
                elif r.width < 1.6 and r.height > 3:
                    add(rules, f"{min(round(r.width * 4) / 4, 3):g}|v", r.height); n_segs += 1
                elif stroked:
                    add(rules, f"{wb}|h{dashed}", 2 * r.width); add(rules, f"{wb}|v{dashed}", 2 * r.height); n_segs += 4
            elif it[0] == "c":
                add(rules, f"{wb}|c", 1)
    paper = ("letter" if (round(W), round(H)) in ((612, 792), (792, 612)) else
             "legal" if 1000 <= max(W, H) <= 1010 else "A4" if abs(W - 595) < 3 or abs(H - 595) < 3 else "other")
    margins = [max(0, min(0.5, v)) for v in (x0 / W, 1 - x1 / W, y0 / H, 1 - y1 / H)] if chars else [0.5] * 4
    return {"typo": typo, "tcol": tcol, "rules": {k: round(v, 1) for k, v in rules.items()}, "scol": scol,
            "fills": {k: round(v, 4) for k, v in fills.items()},
            "geom": [paper, W > H] + [round(m, 3) for m in margins] + [round(min(chars / 5000, 1), 3),
                                                                         round(min(n_segs / 500, 1), 3)]}


def _unit(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n > 0, n, 1)


def _hist(recs: list[dict], key: str) -> np.ndarray:
    keys = sorted({k for r in recs for k in r[key]}); ki = {k: i for i, k in enumerate(keys)}
    X = np.zeros((len(recs), max(len(keys), 1)), np.float32)
    for i, r in enumerate(recs):
        for k, v in r[key].items():
            X[i, ki[k]] = v
    return _unit(X)


class Formatting:
    """Formatting vectors for a list of page_formatting records; pages are indices into that list. Block scores:
    cosine for typography, rules and palette; 1 - mean absolute difference for geometry; FMT_WEIGHTS blend."""

    def __init__(self, recs: list[dict]):
        self.T, self.R = _hist(recs, "typo"), _hist(recs, "rules")
        self.P = _unit(np.concatenate([_hist(recs, "tcol"), _hist(recs, "scol"), _hist(recs, "fills")], 1))
        self.G = np.array([[PAPERS.index(r["geom"][0]), float(r["geom"][1])] + [2 * m for m in r["geom"][2:6]] + list(r["geom"][6:8])
                           for r in recs], np.float32)

    def _geom(self, ga, gb):
        d = np.abs(ga[..., 2:] - gb[..., 2:]).sum(-1) + (ga[..., 0] != gb[..., 0]) + (ga[..., 1] != gb[..., 1])
        return 1 - d / 8

    def parts(self, ai, bi, chunk: int = 2000) -> dict[str, np.ndarray]:
        """Block scores of the pairs (ai[k], bi[k])."""
        ai, bi = np.asarray(ai, int), np.asarray(bi, int)
        out = {k: np.zeros(len(ai), np.float32) for k in FMT_WEIGHTS}
        for s in range(0, len(ai), chunk):
            a, b = ai[s:s + chunk], bi[s:s + chunk]
            out["typography"][s:s + chunk] = (self.T[a] * self.T[b]).sum(1)
            out["rules"][s:s + chunk] = (self.R[a] * self.R[b]).sum(1)
            out["palette"][s:s + chunk] = (self.P[a] * self.P[b]).sum(1)
            out["geometry"][s:s + chunk] = self._geom(self.G[a], self.G[b])
        return out

    def sim(self, ai, bi) -> np.ndarray:
        return sum(FMT_WEIGHTS[k] * v for k, v in self.parts(ai, bi).items())

    def best(self, Q, T, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Each page in Q: its best formatting score against the pages in T, and which (an index into T)."""
        Q, T = np.asarray(Q, int), np.asarray(T, int)
        best, arg = np.zeros(len(Q), np.float32), np.zeros(len(Q), int)
        for s in range(0, len(Q), chunk):
            a = Q[s:s + chunk]
            S = (FMT_WEIGHTS["typography"] * (self.T[a] @ self.T[T].T) + FMT_WEIGHTS["rules"] * (self.R[a] @ self.R[T].T)
                 + FMT_WEIGHTS["palette"] * (self.P[a] @ self.P[T].T)
                 + FMT_WEIGHTS["geometry"] * self._geom(self.G[a][:, None, :], self.G[T][None, :, :]))
            arg[s:s + chunk] = S.argmax(1); best[s:s + chunk] = S.max(1)
        return best, arg


def formatting_pairs(forms: list[str], groups: list, rng, cap: int = 20000) -> dict[str, list[tuple[int, int]]]:
    """Pairs of pages (indices) for the calibration: sibling pages of one form, other forms of the same format group,
    and unrelated pages (another form, another group; a page with no group is its own group)."""
    by_form, by_grp = {}, {}
    for i, (f, g) in enumerate(zip(forms, groups)):
        by_form.setdefault(f, []).append(i); by_grp.setdefault(g or f, []).append(i)
    sib = [(i, j) for ids in by_form.values() for i in ids for j in ids if i < j]
    grp = [(i, j) for ids in by_grp.values() for i in ids for j in ids if i < j and forms[i] != forms[j]]
    unrel, n = [], len(forms)
    while n > 1 and len(unrel) < cap:
        i, j = rng.randrange(n), rng.randrange(n)
        if forms[i] != forms[j] and (groups[i] or forms[i]) != (groups[j] or forms[j]):
            unrel.append((i, j))
    return {"sibling pages": rng.sample(sib, min(cap, len(sib))), "same format group, other form": rng.sample(grp, min(cap, len(grp))),
            "unrelated forms": unrel}


# ---- fake revisions (the calibration) ----

SWAP = {"text": "choice", "choice": "text", "printed": "text"}


def field_fakes(fields: list, rng) -> dict[str, list]:
    """Lightly edited copies of a page's fields: shifted down 4%, shrunk to 92%, a row inserted mid-page, 30% relabelled,
    the top 10% (header) fields removed."""
    out = {"shift": [(x0, y0 + .04, x1, y1 + .04, k) for x0, y0, x1, y1, k in fields if y1 + .04 <= 1] or fields,
           "shrink": [(.04 + .92 * x0, .04 + .92 * y0, .04 + .92 * x1, .04 + .92 * y1, k) for x0, y0, x1, y1, k in fields]}
    mid = float(np.median([(f[1] + f[3]) / 2 for f in fields]))
    out["row"] = [(x0, y0 + (.03 if y0 > mid else 0), x1, y1 + (.03 if y0 > mid else 0), k)
                  for x0, y0, x1, y1, k in fields if y0 <= mid or y1 + .03 <= 1] + [(.08, mid + .005, .92, mid + .025, "text")]
    out["relabel"] = [(x0, y0, x1, y1, SWAP.get(k, "text") if rng.random() < .3 else k) for x0, y0, x1, y1, k in fields]
    out["header"] = [f for f in fields if f[1] >= .10] or fields
    return out


def image_fakes(im) -> dict:
    """Lightly edited copies of a page image (PIL RGB): shifted down 4%, its top 9% replaced by a different header block,
    shrunk to 92%, re-compressed at JPEG quality 30."""
    from PIL import Image, ImageDraw
    w, h = im.size
    shift = Image.new("RGB", (w, h), "white"); shift.paste(im.crop((0, 0, w, int(h * .96))), (0, int(h * .04)))
    head = im.copy(); d = ImageDraw.Draw(head); d.rectangle((0, 0, w, int(h * .09)), fill="white")
    d.rectangle((int(w * .06), int(h * .015), int(w * .22), int(h * .075)), fill=(40, 60, 120))
    d.text((int(w * .3), int(h * .03)), "DEPARTMENT OF SOMETHING ELSE  -  FORM 123-B", fill="black")
    small = Image.new("RGB", (w, h), "white"); small.paste(im.resize((int(w * .92), int(h * .92))), (int(w * .04), int(h * .04)))
    b = io.BytesIO(); im.save(b, "JPEG", quality=30)
    return {"shift": shift, "header": head, "shrink": small, "jpeg": Image.open(io.BytesIO(b.getvalue())).convert("RGB")}


# ---- verdict ----

def failures(rows: list[dict]) -> list[dict]:
    """The rows (one a val / test page: its best score by each measure, under 'wording', 'sscd', 'ltsim') at or over a
    bar, with the measures that failed."""
    bars = {"wording": BAR_WORDING, "sscd": BAR_SSCD, "ltsim": BAR_LTSIM}
    out = []
    for r in rows:
        hit = [m for m, bar in bars.items() if r.get(m) is not None and r[m] >= bar]
        if hit:
            out.append({**r, "failed": hit})
    return out


def copies(query: list[str], pages: dict, vec_of: dict, bar_wording: float = BAR_WORDING,
           bar_sscd: float = BAR_SSCD, chunk: int = 256) -> list[dict]:
    """Copies of the `query` pages among every other form's pages, for giving a new form its side (petey_dataset.split):
    for each query page and each other form, its best page at or over a copy bar, by wording (IDF over all `pages`) and
    by SSCD whole page (pages with a vector in `vec_of`). `pages` as the leakage cache holds them ({page id: {form,
    vocab}}). [{page, form, other, other_form, measure, score}], strongest first."""
    ids = sorted(pages)
    idx = {p: i for i, p in enumerate(ids)}
    form = np.array([pages[p]["form"] for p in ids])
    q = [p for p in query if p in idx]
    best: dict[tuple, dict] = {}

    def keep(p, j, others, measure, score):
        k = (p, others[j][1])
        if score > best.get(k, {}).get("score", -1):
            best[k] = {"page": p, "form": pages[p]["form"], "other": others[j][0], "other_form": others[j][1],
                       "measure": measure, "score": round(float(score), 4)}

    X = wording_vectors([pages[p]["vocab"] for p in ids])
    pairs = list(zip(ids, form))
    for s in range(0, len(q), chunk):
        part = q[s:s + chunk]
        W = (X[[idx[p] for p in part]] @ X.T).toarray()
        for r, p in enumerate(part):
            w = W[r]
            w[form == pages[p]["form"]] = -1
            for j in np.nonzero(w >= bar_wording)[0]:
                keep(p, j, pairs, "wording", w[j])
    hv = [p for p in ids if p in vec_of]
    if hv:
        V = np.stack([np.asarray(vec_of[p])[0] for p in hv])
        hform = np.array([pages[p]["form"] for p in hv])
        hpairs = list(zip(hv, hform))
        qv = [p for p in q if p in vec_of]
        for s in range(0, len(qv), chunk):
            part = qv[s:s + chunk]
            S = np.stack([np.asarray(vec_of[p])[0] for p in part]) @ V.T
            for r, p in enumerate(part):
                v = S[r]
                v[hform == pages[p]["form"]] = -1
                for j in np.nonzero(v >= bar_sscd)[0]:
                    keep(p, j, hpairs, "sscd", v[j])
    return sorted(best.values(), key=lambda r: (-r["score"], r["page"], r["other_form"]))


def percentiles(x, qs=(1, 5, 25, 50)) -> Optional[list[float]]:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], np.float64)
    return [round(float(v), 3) for v in np.percentile(x, qs)] if len(x) else None
