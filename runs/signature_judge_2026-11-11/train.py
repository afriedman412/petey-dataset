"""Signature judge, step 2: a logistic regression on fields.jsonl. Fitted on split v2's train side, the strength and
the cut chosen on val, test scored once at that cut. Words are direction-tagged 0/1 flags (I:signature, B:signature,
...), left unscaled (scaling them is what let rare words outweigh "signature" in the old printed model); only the
numbers are scaled.

    venv/bin/python runs/signature_judge_2026-11-11/train.py   -> model.json, scores.jsonl, report.txt
"""
import json, math, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import minimize

HERE = Path(__file__).parent
TOK = re.compile(r"[a-z]{2,}")
SIGNING = re.compile(r"\b(sign|signs|signed|signer|signers|signature|signatures|signatory|signing|firma)\b", re.I)
DATE = re.compile(r"\b(date|dated|mm|dd|yy|yyyy|month|day|year)\b", re.I)
SIDES = ["I", "L", "R", "A", "B"]
MIN_DF = 25


def numeric(r: dict) -> dict:
    x0, y0, x1, y1 = r["rect"]
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    f = {"log_w": math.log(w), "log_h": math.log(h), "aspect": math.log(w / h), "x": x0 / r["pw"], "y": y0 / r["ph"],
         "w_share": w / r["pw"], "rank_y": r["rank_y"], "n_line": math.log1p(r["n_line"]),
         "gap_l": math.log1p(max(r["gap_l"], 0)) if r["gap_l"] is not None else 0.0, "no_l": float(r["gap_l"] is None),
         "gap_r": math.log1p(max(r["gap_r"], 0)) if r["gap_r"] is not None else 0.0, "no_r": float(r["gap_r"] is None),
         "own_cues": float(min(r["own_cues"], 3)), "cue_d": math.log1p(r["cue_d"]),
         "nearest_cue_owned": float(r["nearest_cue_owned"]), "log_boxes": math.log1p(r["n_boxes"])}
    for s in SIDES:
        c = r["ctx"][s]; t = c["text"]
        f[f"{s}_has"] = float(bool(t))
        f[f"{s}_gap"] = math.log1p(max(c["gap"], 0)) if t else 0.0
        f[f"{s}_blocked"] = float(c["blocked"])
        f[f"{s}_cue"] = float(bool(SIGNING.search(t)))
        f[f"{s}_cue_near"] = float(bool(SIGNING.search(t)) and not c["blocked"] and c["gap"] < 15)
        f[f"{s}_date"] = float(bool(DATE.search(t)))
        f[f"{s}_len"] = math.log1p(len(TOK.findall(t.lower())))
    for k in ("nl", "nr", "nr_inside"):
        t = r["ctx"].get(k) or ""
        f[f"{k}_cue"] = float(bool(SIGNING.search(t)))
        f[f"{k}_date"] = float(bool(DATE.search(t)))
    return f


def tokens(r: dict) -> set:
    out = set()
    for s in SIDES:
        out |= {f"{s}:{t}" for t in TOK.findall(r["ctx"][s]["text"].lower())}
    for k in ("nl", "nr"):
        out |= {f"{k}:{t}" for t in TOK.findall((r["ctx"].get(k) or "").lower())}
    return out


def matrix(recs, num_names, mean, std, vocab):
    rows, cols, vals = [], [], []
    nn = len(num_names)
    for i, r in enumerate(recs):
        f = numeric(r)
        for j, k in enumerate(num_names):
            rows.append(i); cols.append(j); vals.append((f[k] - mean[j]) / std[j])
        for t in tokens(r):
            j = vocab.get(t)
            if j is not None:
                rows.append(i); cols.append(nn + j); vals.append(1.0)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(recs), nn + len(vocab)))


def fit(X, y, lam, wpos):
    sw = np.where(y == 1, wpos, 1.0)
    def loss(wb):
        w, b = wb[:-1], wb[-1]
        z = X @ w + b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        l = -(sw * (y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))).sum() / sw.sum() + lam * (w @ w)
        g = sw * (p - y) / sw.sum()
        return l, np.concatenate([X.T @ g + 2 * lam * w, [g.sum()]])
    res = minimize(loss, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x[:-1], res.x[-1]


def prob(X, w, b):
    return 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))


def prf(y, p, cut):
    tp = int(((p >= cut) & (y == 1)).sum()); fp = int(((p >= cut) & (y == 0)).sum()); fn = int(((p < cut) & (y == 1)).sum())
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return P, R, 2 * P * R / max(P + R, 1e-9), tp, fp, fn


if __name__ == "__main__":
    recs = [json.loads(l) for l in open(HERE / "fields.jsonl")]
    by = defaultdict(list)
    for r in recs:
        if r["label"] is not None:
            by[r["side"]].append(r)
    tr, va, te = by["train"], by["val"], by["test"]
    num_names = list(numeric(tr[0]))
    N = np.array([[numeric(r)[k] for k in num_names] for r in tr])
    mean, std = N.mean(0), N.std(0) + 1e-6
    df = Counter(t for r in tr for t in tokens(r))
    vocab = {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= MIN_DF))}
    Xtr, Xva, Xte = (matrix(s, num_names, mean, std, vocab) for s in (tr, va, te))
    ytr, yva, yte = (np.array([r["label"] for r in s], float) for s in (tr, va, te))
    out = [f"fields: train {len(tr)} ({int(ytr.sum())} signatures), val {len(va)} ({int(yva.sum())}), "
           f"test {len(te)} ({int(yte.sum())}); features {len(num_names)} numbers + {len(vocab)} words"]
    best = None
    for lam in (1e-5, 1e-4, 1e-3):
        for wpos in (1.0, 5.0, 20.0):
            w, b = fit(Xtr, ytr, lam, wpos)
            pva = prob(Xva, w, b)
            cut, f1 = max(((c, prf(yva, pva, c)[2]) for c in np.arange(0.05, 0.96, 0.01)), key=lambda t: t[1])
            out.append(f"  lam {lam:g} wpos {wpos:g}: val F1 {f1:.3f} at cut {cut:.2f}")
            if best is None or f1 > best[0]:
                best = (f1, lam, wpos, cut, w, b)
    f1, lam, wpos, cut, w, b = best
    pva, pte = prob(Xva, w, b), prob(Xte, w, b)
    for name, y, p in (("val", yva, pva), ("test", yte, pte)):
        P, R, F, tp, fp, fn = prf(y, p, cut)
        out.append(f"{name} at cut {cut:.2f} (lam {lam:g}, wpos {wpos:g}): P {P:.3f} R {R:.3f} F1 {F:.3f}  tp {tp} fp {fp} fn {fn}")
    for name, s, p in (("val", va, pva), ("test", te, pte)):
        c = defaultdict(lambda: [0, 0])
        for r, q in zip(s, p):
            c[(r["label_src"], r["label"])][0] += 1; c[(r["label_src"], r["label"])][1] += int(q >= cut)
        out.append(f"{name} by label source (fields, judged signature): " +
                   ", ".join(f"{k[0]}={k[1]}: {v[1]}/{v[0]}" for k, v in sorted(c.items(), key=str)))
    names = num_names + sorted(vocab, key=vocab.get)
    order = np.argsort(w)
    out.append("strongest for: " + ", ".join(f"{names[i]} {w[i]:+.2f}" for i in order[::-1][:30]))
    out.append("strongest against: " + ", ".join(f"{names[i]} {w[i]:+.2f}" for i in order[:30]))
    (HERE / "report.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    json.dump({"num_names": num_names, "mean": mean.tolist(), "std": std.tolist(), "vocab": vocab,
               "w": w.tolist(), "b": float(b), "cut": float(cut), "lam": lam, "wpos": wpos},
              open(HERE / "model.json", "w"))
    with open(HERE / "scores.jsonl", "w") as f:
        for s, p in ((va, pva), (te, pte)):
            for r, q in zip(s, p):
                f.write(json.dumps({"bid": r["bid"], "id": r["id"], "name": r["name"], "page": r["page"], "side": r["side"],
                                    "label": r["label"], "label_src": r["label_src"], "p": round(float(q), 4)}) + "\n")
