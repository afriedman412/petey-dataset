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
BAR_LTSIM = 0.85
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


def percentiles(x, qs=(1, 5, 25, 50)) -> Optional[list[float]]:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], np.float64)
    return [round(float(v), 3) for v in np.percentile(x, qs)] if len(x) else None
