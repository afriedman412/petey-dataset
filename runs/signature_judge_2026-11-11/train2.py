"""Signature judge, round 2 (2026-11-11): does knowing which way captions read help? Three arms on the same split,
scored on test with Andrew's error-sheet verdicts as the test labels where he gave one (yes = signature, no /
adjacent = not, invalid / maybe = left out):

    v0         train.py's features
    direction  + for each side, whether another box sits just past the words (whose caption is it?) and how near,
               + the page's convention: of its text boxes with a caption hugging above or below, the share above
                 / below, crossed with a signing word on that side
    weighted   direction, with the non-signature boxes beside a signing word counted 3x / 5x

    venv/bin/python runs/signature_judge_2026-11-11/train2.py   -> report2.txt, scores2.jsonl
"""
import json, math
from collections import Counter, defaultdict
import numpy as np
import train as T

HUG = 5.0


def conventions(recs):
    """(bid, page) -> (share above, share below) of the page's text boxes whose nearest caption hugs one side only."""
    c = defaultdict(lambda: [0, 0])
    for r in recs:
        a, b = r["ctx"]["A"], r["ctx"]["B"]
        ha = bool(a["text"]) and 0 <= a["gap"] < HUG and not a["blocked"]
        hb = bool(b["text"]) and 0 <= b["gap"] < HUG and not b["blocked"]
        if ha != hb:
            c[(r["bid"], r["page"])][0 if ha else 1] += 1
    return {k: (v[0] / (sum(v) + 1), v[1] / (sum(v) + 1)) for k, v in c.items()}


CONV = {}
BASE = T.numeric


def numeric(r):
    f = BASE(r)
    up, down = CONV.get((r["bid"], r["page"]), (0.0, 0.0))
    f["conv_above"], f["conv_below"] = up, down
    for s in ("L", "R", "A", "B"):
        c = r["ctx"][s]; fg = c.get("far_gap")
        far = fg is not None
        f[f"{s}_far"] = float(far)
        f[f"{s}_far_closer"] = float(far and fg < c["gap"])
        cue = f[f"{s}_cue_near"]
        f[f"{s}_cue_far"] = cue * float(far)
        f[f"{s}_cue_far_closer"] = cue * f[f"{s}_far_closer"]
        f[f"{s}_cue_alone"] = cue * float(not far)
    for s, own, other in (("A", "conv_below", "conv_above"), ("B", "conv_above", "conv_below")):
        # a caption above a box is its own when the page puts captions above boxes, a neighbour's when below
        f[f"{s}_cue_conv_own"] = f[f"{s}_cue_far"] * f[own]
        f[f"{s}_cue_conv_other"] = f[f"{s}_cue_far"] * f[other]
    return f


def build(tr, va, te, num_fn):
    names = list(num_fn(tr[0]))
    N = np.array([[num_fn(r)[k] for k in names] for r in tr])
    mean, std = N.mean(0), N.std(0) + 1e-6
    df = Counter(t for r in tr for t in T.tokens(r))
    vocab = {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= T.MIN_DF))}
    old = T.numeric
    T.numeric = num_fn
    try:
        X = [T.matrix(s, names, mean, std, vocab) for s in (tr, va, te)]
    finally:
        T.numeric = old
    return X, names, vocab


def fit_w(X, y, lam, sw):
    from scipy.optimize import minimize
    def loss(wb):
        w, b = wb[:-1], wb[-1]
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
        l = -(sw * (y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))).sum() / sw.sum() + lam * (w @ w)
        g = sw * (p - y) / sw.sum()
        return l, np.concatenate([X.T @ g + 2 * lam * w, [g.sum()]])
    res = minimize(loss, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x[:-1], res.x[-1]


def near_cue(r):
    return any(T.SIGNING.search(r["ctx"][s]["text"]) and r["ctx"][s]["gap"] < 15 for s in ("L", "R", "A", "B", "I"))


if __name__ == "__main__":
    recs = [json.loads(l) for l in open(T.HERE / "fields.jsonl")]
    CONV.update(conventions(recs))
    sheet = T.HERE / "errors_sheet"
    cards = {c["code"]: c for c in json.load(open(sheet / "cards.json"))}
    fix = {}
    for v in json.load(open(sheet / "verdicts.json")):
        c = cards[v["code"]]
        fix[(c["bid"], c["id"])] = None if v["invalid"] or v["verdict"] not in ("yes", "no", "adj") else int(v["verdict"] == "yes")
    by = defaultdict(list)
    for r in recs:
        if r["side"] == "test" and (r["bid"], r["id"]) in fix:
            r = dict(r, label=fix[(r["bid"], r["id"])], label_src="andrew_errors")
        if r["label"] is not None:
            by[r["side"]].append(r)
    tr, va, te = by["train"], by["val"], by["test"]
    ytr, yva, yte = (np.array([r["label"] for r in s], float) for s in (tr, va, te))
    hard = np.array([float(r["label"] == 0 and near_cue(r)) for r in tr])
    out = [f"train {len(tr)} ({int(ytr.sum())} signatures, {int(hard.sum())} non-signatures beside a signing word); "
           f"val {len(va)} ({int(yva.sum())}); test {len(te)} ({int(yte.sum())}, Andrew's {sum(1 for r in te if r['label_src'] == 'andrew_errors')} corrections in)"]
    scores = {}
    for arm, fn, weights in (("v0", BASE, (1,)), ("direction", numeric, (1,)), ("weighted", numeric, (3, 5))):
        X, names, vocab = build(tr, va, te, fn)
        best = None
        for hw in weights:
            sw = 1.0 + (hw - 1) * hard
            for lam in (1e-5, 1e-4):
                w, b = fit_w(X[0], ytr, lam, sw)
                pva = T.prob(X[1], w, b)
                cut, f1 = max(((c, T.prf(yva, pva, c)[2]) for c in np.arange(0.05, 0.96, 0.01)), key=lambda t: t[1])
                if best is None or f1 > best[0]:
                    best = (f1, hw, lam, cut, w, b)
        f1, hw, lam, cut, w, b = best
        pte = T.prob(X[2], w, b); scores[arm] = pte
        P, R, F, tp, fp, fn_ = T.prf(yte, pte, cut)
        out.append(f"{arm:9} (x{hw} beside-cue weight, lam {lam:g}, cut {cut:.2f}): val F1 {f1:.3f} | test P {P:.3f} R {R:.3f} "
                   f"F1 {F:.3f}  tp {tp} fp {fp} fn {fn_}")
        if arm != "v0":
            allnames = names + sorted(vocab, key=vocab.get)
            new = [i for i, n in enumerate(names) if n not in BASE(tr[0])]
            out.append("   new features: " + ", ".join(f"{allnames[i]} {w[i]:+.2f}" for i in sorted(new, key=lambda i: -abs(w[i]))[:14]))
    (T.HERE / "report2.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    with open(T.HERE / "scores2.jsonl", "w") as f:
        for i, r in enumerate(te):
            f.write(json.dumps({"bid": r["bid"], "id": r["id"], "page": r["page"], "label": r["label"],
                                **{a: round(float(s[i]), 4) for a, s in scores.items()}}) + "\n")
