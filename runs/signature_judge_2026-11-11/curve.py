"""Learning curve: the judge fitted on 25 / 50 / 100% of the train forms (by format group), val F1 at its best cut."""
import json, random
from collections import Counter, defaultdict
import numpy as np
import train as T
recs = [json.loads(l) for l in open(T.HERE / "fields.jsonl")]
by = defaultdict(list)
for r in recs:
    if r["label"] is not None: by[r["side"]].append(r)
groups = sorted({r["group"] for r in by["train"]}); random.Random(7).shuffle(groups)
va = by["val"]; yva = np.array([r["label"] for r in va], float)
for share in (0.25, 0.5, 1.0):
    keep = set(groups[: int(len(groups) * share)])
    tr = [r for r in by["train"] if r["group"] in keep]
    names = list(T.numeric(tr[0])); N = np.array([[T.numeric(r)[k] for k in names] for r in tr])
    mean, std = N.mean(0), N.std(0) + 1e-6
    df = Counter(t for r in tr for t in T.tokens(r))
    vocab = {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= max(5, int(T.MIN_DF * share))))}
    Xtr, Xva = T.matrix(tr, names, mean, std, vocab), T.matrix(va, names, mean, std, vocab)
    ytr = np.array([r["label"] for r in tr], float)
    w, b = T.fit(Xtr, ytr, 1e-5, 1.0); p = T.prob(Xva, w, b)
    cut, f1 = max(((c, T.prf(yva, p, c)[2]) for c in np.arange(0.05, 0.96, 0.01)), key=lambda t: t[1])
    print(f"{share:.0%} of train forms: {int(ytr.sum())} signatures, val F1 {f1:.3f} (cut {cut:.2f})", flush=True)
