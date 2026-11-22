"""Does a page's field inventory explain how hard it is, and does an unusual inventory hurt? (2026-11-10)

Field inventory: a page's fields counted by kind (text / choice / printed) x width x height (scaled to the page), no
positions. Pages compared by Bray-Curtis dissimilarity (0 same inventory, 1 nothing in common). Pages and fields from
the leakage tool's cache (runs/leakage/cache/pages.json); look = SSCD whole-page vectors from the same cache.

On the k-fold (each key page scored by the fold model that never saw its form; its training set = the other folds'
forms):
  1. difficulty: out-of-fold ridge regression of a page's F1 from its inventory, from its look (SSCD), from both: R^2
  2. novelty: a page's distance to the nearest training page by inventory, look and wording, binned; our F1 per bin
     against FFDNet-L's (never trained on our folds: its trend is difficulty alone)
Read-only. venv/bin/python runs/training/inventory_vs_score.py
"""
import collections, json, sys
from pathlib import Path
import numpy as np

DS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DS))
import petey_dataset as D
from petey_dataset import leakage as LK
from petey_dataset.benchmark.score import score_page

PRED = D.BENCHMARK / "predictions"
WB = [0, .1, .25, .5, 9]           # field width, share of page width
HB = [0, .012, .02, .04, 9]        # field height, share of page height
KINDS = ["text", "choice", "printed"]
MIN_FIELDS = 10                    # per-page F1 only on pages with this many key fields


def inventory(fields):
    v = np.zeros(len(KINDS) * 16, np.float32)
    for x0, y0, x1, y1, k in fields:
        w = np.searchsorted(WB, x1 - x0, side="right") - 1; h = np.searchsorted(HB, y1 - y0, side="right") - 1
        v[KINDS.index(k if k in KINDS else "text") * 16 + min(w, 3) * 4 + min(h, 3)] += 1
    return v


def bray_curtis_min(Q, T, chunk=256):
    """Each row of Q: smallest Bray-Curtis dissimilarity to any row of T."""
    out = np.empty(len(Q), np.float32); ts = T.sum(1)
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk]
        num = np.abs(q[:, None, :] - T[None, :, :]).sum(-1)
        out[s:s + chunk] = (num / (q.sum(1)[:, None] + ts[None, :] + 1e-9)).min(1)
    return out


def f1(h, f, k):
    p = h / f if f else 0; r = h / k if k else 0
    return 2 * p * r / (p + r) if p + r else 0


def ridge_r2(X, y, groups, lam=10.0):
    """Out-of-fold R^2 of a ridge regression (features standardised within each training fold)."""
    pred = np.empty_like(y)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = (X[tr] - mu) / sd; b = y[tr] - y[tr].mean()
        w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)
        pred[te] = ((X[te] - mu) / sd) @ w + y[tr].mean()
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    pages = json.load((D.RUNS / "leakage/cache/pages.json").open())
    z = np.load(D.RUNS / "leakage/cache/sscd.npz")
    V = z["vecs"]                                      # once: indexing the npz reloads it every time
    vec = {str(p): V[i, 0] for i, p in enumerate(z["ids"])}
    folds = json.load((D.RUNS / "training/v1/folds.json").open())
    fold_of = {f: k for k, d in folds.items() for f in d["forms"]}
    allp = [p for p in pages if p in vec]
    INV = {p: inventory(pages[p]["fields"]) for p in allp}
    X = LK.wording_vectors([pages[p]["vocab"] for p in allp]); xi = {p: i for i, p in enumerate(allp)}

    rows = []
    for k, d in folds.items():
        held = [p for p in d["test_pids"] if p in vec and (PRED / f"rfdetr_fold{k}" / f"{p}.json").exists()
                and (PRED / "ffdnet_l" / f"{p}.json").exists() and (D.KEY / f"{p}.json").exists()]
        gone = [p for p in d["test_pids"] if not (D.KEY / f"{p}.json").exists()]
        if gone:
            print(f"fold {k}: {len(gone)} held-out pages no longer in the key (ignored or rebuilt since), left out")
        train = [p for p in allp if fold_of.get(pages[p]["form"]) != k]
        bc = bray_curtis_min(np.stack([INV[p] for p in held]), np.stack([INV[p] for p in train]))
        sb, _ = LK.best_dense(np.stack([vec[p] for p in held]), np.stack([vec[p] for p in train]))
        wb, _ = LK.best_sparse(X[[xi[p] for p in held]], X[[xi[p] for p in train]])
        for i, p in enumerate(held):
            key = json.load((D.KEY / f"{p}.json").open())
            c = {m: score_page(key, json.load((PRED / src / f"{p}.json").open()))
                 for m, src in (("ours", f"rfdetr_fold{k}"), ("ffdnet", "ffdnet_l"))}
            rows.append({"page": p, "fold": int(k), "inv_nov": float(bc[i]), "look_nov": float(1 - sb[i]),
                         "word_nov": float(1 - wb[i]), "n": int(c["ours"]["found_key"]),
                         **{m: (cc["found_hit"], cc["found_found"], cc["found_key"]) for m, cc in c.items()}})
    print(f"{len(rows)} held-out key pages over {len(folds)} folds\n")

    # 1. difficulty
    R = [r for r in rows if r["n"] >= MIN_FIELDS]
    groups = np.array([r["fold"] for r in R])
    inv = np.stack([INV[r["page"]] for r in R]); tot = inv.sum(1, keepdims=True)
    Xi = np.hstack([inv / np.maximum(tot, 1), np.log1p(tot)])
    Xl = np.stack([vec[r["page"]] for r in R])
    print(f"1. How much of a page's score does each description explain? (out-of-fold R^2, {len(R)} pages with "
          f"{MIN_FIELDS}+ fields)\n")
    print("| description | ours | FFDNet-L |\n|---|---|---|")
    for lab, F in (("field inventory (kinds x sizes, 49 numbers)", Xi), ("look (SSCD, 512 numbers)", Xl),
                   ("both", np.hstack([Xi, Xl]))):
        cells = [f"{ridge_r2(F, np.array([f1(*r[m]) for r in R]), groups, lam=10.0 if F.shape[1] < 100 else 300.0):.2f}"
                 for m in ("ours", "ffdnet")]
        print(f"| {lab} | " + " | ".join(cells) + " |")

    # 2. novelty
    print("\n2. Does an unusual page score lower? Pooled F1 by distance to the nearest training page "
          "(quintiles; FFDNet-L never trained on these folds, so its trend is difficulty alone)\n")
    for meas, lab in (("inv_nov", "field inventory (Bray-Curtis)"), ("look_nov", "look (1 - SSCD cosine)"),
                      ("word_nov", "wording (1 - TF-IDF cosine)")):
        v = np.array([r[meas] for r in rows]); qs = np.quantile(v, [0, .2, .4, .6, .8, 1])
        print(f"**{lab}**\n\n| distance | pages | ours | FFDNet-L | gap |\n|---|---|---|---|---|")
        for lo, hi in zip(qs, qs[1:]):
            sel = [r for r in rows if lo <= r[meas] <= hi]
            s = {m: f1(*np.sum([r[m] for r in sel], 0)) for m in ("ours", "ffdnet")}
            print(f"| {lo:.2f}-{hi:.2f} | {len(sel)} | {s['ours'] * 100:.1f} | {s['ffdnet'] * 100:.1f} | "
                  f"{(s['ours'] - s['ffdnet']) * 100:+.1f} |")
        print()
    json.dump(rows, (DS / "runs/training/inventory_vs_score.json").open("w"))


if __name__ == "__main__":
    main()
