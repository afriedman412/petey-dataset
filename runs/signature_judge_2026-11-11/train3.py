"""Signature judge, round 3 (2026-11-11): the sandwich sheet showed the labels are right (67 of 70) and what tells the
hard cases apart: the box beside a signature already has its OWN short caption that is not a signing one ("Title",
"Given name", "Date:", "Date of Signature"). Adds, to round 2's features:

    {s}_plain     a short caption (8 words or fewer) hugging that side (gap < 6, nothing between) with no signing word
    own_plain     any side (or inside) has one
    cue_vs_plain  a signing word near one side AND a plain caption hugging another
    {s}_sign_kind a signing word in the same caption as a date / name / title / ... word ("Date of Signature")

    venv/bin/python runs/signature_judge_2026-11-11/train3.py   -> report3.txt
"""
import json, re, sys
from collections import defaultdict
import numpy as np
import train as T, train2 as T2

KIND = re.compile(r"\b(date|dated|name|names|title|print|printed|position|capacity|relationship|phone|telephone|address|"
                  r"email|number|no|id|license|initial|initials|mm|dd|yyyy)\b", re.I)


def numeric(r):
    f = T2.numeric(r)
    plain = {}
    for s in ("I", "L", "A", "B", "R"):
        c = r["ctx"][s]; t = c["text"]; n = len(T.TOK.findall(t.lower()))
        hug = bool(t) and n <= 8 and (s == "I" or (0 <= c["gap"] < 6 and not c["blocked"]))
        plain[s] = hug and not T.SIGNING.search(t)
        f[f"{s}_plain"] = float(plain[s])
        f[f"{s}_sign_kind"] = float(bool(T.SIGNING.search(t) and KIND.search(t)))
        f[f"{s}_plain_kind"] = float(plain[s] and bool(KIND.search(t)))
    cues = [s for s in ("L", "A", "B", "R") if f[f"{s}_cue_near"]]
    f["own_plain"] = float(any(plain.values()))
    f["cue_vs_plain"] = float(any(plain[o] for s in cues for o in ("I", "L", "A", "B") if o != s))
    f["cue_vs_plain_kind"] = float(any(f[f"{o}_plain_kind"] for s in cues for o in ("I", "L", "A", "B") if o != s))
    f["cue_alone_clean"] = float(bool(cues) and not f["cue_vs_plain"])
    return f


if __name__ == "__main__":
    recs = [json.loads(l) for l in open(T.HERE / "fields.jsonl")]
    T2.CONV.update(T2.conventions(recs))
    sheet = T.HERE / "errors_sheet"
    cards = {c["code"]: c for c in json.load(open(sheet / "cards.json"))}
    fix = {}
    for v in json.load(open(sheet / "verdicts.json")):
        c = cards[v["code"]]
        fix[(c["bid"], c["id"])] = None if v["invalid"] or v["verdict"] not in ("yes", "no", "adj") else int(v["verdict"] == "yes")
    by = defaultdict(list)
    for r in recs:
        if r["side"] == "test" and (r["bid"], r["id"]) in fix:
            r = dict(r, label=fix[(r["bid"], r["id"])])
        if r["label"] is not None:
            by[r["side"]].append(r)
    tr, va, te = by["train"], by["val"], by["test"]
    ytr, yva, yte = (np.array([r["label"] for r in s], float) for s in (tr, va, te))
    X, names, vocab = T2.build(tr, va, te, numeric)
    best = None
    for lam in (1e-5, 1e-4):
        w, b = T2.fit_w(X[0], ytr, lam, np.ones(len(ytr)))
        pva = T.prob(X[1], w, b)
        cut, f1 = max(((c, T.prf(yva, pva, c)[2]) for c in np.arange(0.05, 0.96, 0.01)), key=lambda t: t[1])
        if best is None or f1 > best[0]:
            best = (f1, lam, cut, w, b)
    f1, lam, cut, w, b = best
    pte = T.prob(X[2], w, b)
    P, R, F, tp, fp, fn = T.prf(yte, pte, cut)
    base = set(T2.numeric(tr[0]))
    new = [i for i, n in enumerate(names) if n not in base]
    out = [f"round 3 (lam {lam:g}, cut {cut:.2f}): val F1 {f1:.3f} | test P {P:.3f} R {R:.3f} F1 {F:.3f}  tp {tp} fp {fp} fn {fn}",
           "   new features: " + ", ".join(f"{names[i]} {w[i]:+.2f}" for i in sorted(new, key=lambda i: -abs(w[i]))[:16])]
    (T.HERE / "report3.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    json.dump({"names": names, "vocab": vocab, "w": w.tolist(), "b": float(b), "cut": float(cut), "lam": lam},
              open(T.HERE / "model3.json", "w"))
    with open(T.HERE / "scores3.jsonl", "w") as fo:
        for r, q in zip(va + te, np.concatenate([pva, pte])):
            fo.write(json.dumps({"bid": r["bid"], "id": r["id"], "name": r["name"], "page": r["page"], "side": r["side"],
                                 "label": r["label"], "p": round(float(q), 4)}) + "\n")
