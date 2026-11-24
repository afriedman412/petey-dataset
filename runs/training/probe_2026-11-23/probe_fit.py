"""Probe experiment, box half 2 (2026-11-23): fits and reports. Reads regions.json and every feats_<model>.npz in
--out (probe_feats.py). Per model and layer, a logistic regression (standardized, balanced classes, C 0.1) learns
key field vs non-field region on the val pages, then scores the test pages. Reported on test, as AUC (0.5 = chance,
1 = perfect) against the same negatives:

    found     key fields the manual-only detector found
    missed    the ones it missed; split into "low box" (it had a box there below the cut) and "no box"
    m-blank / m-ink   missed fields against blank-paper negatives only / printed-mark negatives only
    rec@95    share of missed fields the probe still passes at the score that keeps 95% of found fields

Then linear CKA (Kornblith et al. 2019) between models' features over the same test regions (box half), per layer.
Writes results.json and report.md beside the features.

    python probe_fit.py --regions regions.json --out /data/out/probe
"""
import argparse, json, time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ORDER = ["pixels", "random", "dinov2", "coco", "ffdetr", "ours_s1", "both_s1", "3c"]
LAYERS = ["px", "L3", "L6", "L9", "L12", "P"]


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def fmt(v):
    return "  -  " if v is None else f"{v:.3f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.1)
    a = ap.parse_args()
    R = json.load(open(a.regions))["regions"]
    out = Path(a.out)
    models = [m for m in ORDER if (out / f"feats_{m}.npz").exists()]
    res, feats_test = {"probe": {}, "cka": {}}, {}
    for model in models:
        d = np.load(out / f"feats_{model}.npz")
        rg = [R[j] for j in d["rows"]]
        side = np.array([r["side"] for r in rg])
        y = np.array([r["role"] == "pos" for r in rg])
        st = np.array([r.get("status", "") for r in rg])
        ng = np.array([r.get("neg", "") for r in rg])
        low = np.array([bool(r.get("low")) for r in rg])
        kind = np.array([r["kind"] for r in rg])
        tr, te = side == "val", side == "test"
        for layer in [l for l in LAYERS if l in d.files]:
            t0 = time.time()
            X = d[layer].astype(np.float32)
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=a.C, class_weight="balanced", max_iter=3000).fit(sc.transform(X[tr]), y[tr])
            s = clf.decision_function(sc.transform(X[te]))
            yt, stt, ngt, lowt, kt = y[te], st[te], ng[te], low[te], kind[te]
            neg, found, miss = s[~yt], s[stt == "found"], s[stt == "missed"]
            cut95 = np.percentile(found, 5) if len(found) else None
            r = {"found": auc(found, neg), "missed": auc(miss, neg),
                 "missed_low": auc(s[(stt == "missed") & lowt], neg), "missed_nobox": auc(s[(stt == "missed") & ~lowt], neg),
                 "m_blank": auc(miss, s[ngt == "blank"]), "m_ink": auc(miss, s[ngt == "ink"]),
                 "rec95": float((miss >= cut95).mean()) if cut95 is not None and len(miss) else None,
                 "fpr95": float((neg >= cut95).mean()) if cut95 is not None else None,
                 "by_kind": {k: {"found": auc(s[(stt == "found") & (kt == k)], neg), "missed": auc(s[(stt == "missed") & (kt == k)], neg)}
                             for k in ("text", "choice", "printed")},
                 "n": {"train": int(tr.sum()), "test_found": int(len(found)), "test_missed": int(len(miss)), "test_neg": int(len(neg))}}
            res["probe"][f"{model}/{layer}"] = r
            print(model, layer, f"found {fmt(r['found'])} missed {fmt(r['missed'])} rec95 {fmt(r['rec95'])} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if layer != "px":
                feats_test.setdefault(model, {})[layer] = X[te][:, : X.shape[1] // 2]   # box half
        json.dump(res, (out / "results.json").open("w"), indent=1)
    # CKA over the same test regions (all models share regions.json's rows when run on every page)
    rng = np.random.default_rng(0)
    nets = [m for m in models if m in feats_test]
    n = min(len(next(iter(feats_test[m].values()))) for m in nets) if nets else 0
    pick = rng.choice(n, size=min(n, 20000), replace=False) if n else []
    for i, m1 in enumerate(nets):
        for m2 in nets[i + 1:]:
            for layer in ("L3", "L6", "L9", "L12", "P"):
                if layer in feats_test[m1] and layer in feats_test[m2]:
                    res["cka"][f"{m1}|{m2}|{layer}"] = cka(feats_test[m1][layer][pick], feats_test[m2][layer][pick])
    if "ours_s1" in feats_test and "coco" in feats_test:
        for l1 in feats_test["coco"]:
            for l2 in feats_test["ours_s1"]:
                res["cka"][f"coco:{l1}|ours_s1:{l2}"] = cka(feats_test["coco"][l1][pick], feats_test["ours_s1"][l2][pick])
    json.dump(res, (out / "results.json").open("w"), indent=1)
    # report
    L = ["# Probe report", "", f"Test AUC, key field vs non-field region (probe trained on val). Models: {', '.join(models)}.", "",
         "| model | layer | found | missed | missed, low box | missed, no box | m-blank | m-ink | rec@95 | neg pass@95 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in res["probe"].items():
        m, l = k.split("/")
        L.append(f"| {m} | {l} | {fmt(r['found'])} | {fmt(r['missed'])} | {fmt(r['missed_low'])} | {fmt(r['missed_nobox'])} | "
                 f"{fmt(r['m_blank'])} | {fmt(r['m_ink'])} | {fmt(r['rec95'])} | {fmt(r['fpr95'])} |")
    L += ["", "Missed AUC by kind (text / choice / printed):", "", "| model | layer | text | choice | printed |", "|---|---|---|---|---|"]
    for k, r in res["probe"].items():
        m, l = k.split("/")
        bk = r["by_kind"]
        L.append(f"| {m} | {l} | {fmt(bk['text']['missed'])} | {fmt(bk['choice']['missed'])} | {fmt(bk['printed']['missed'])} |")
    L += ["", "Linear CKA between models, same layer, over the same test regions (1 = same representation up to rotation):", "",
          "| pair | L3 | L6 | L9 | L12 | P |", "|---|---|---|---|---|---|"]
    pairs = sorted({k.rsplit("|", 1)[0] for k in res["cka"] if not k.startswith("coco:")})
    for p in pairs:
        L.append(f"| {p.replace('|', ' vs ')} | " + " | ".join(fmt(res["cka"].get(f"{p}|{l}")) for l in ("L3", "L6", "L9", "L12", "P")) + " |")
    if any(k.startswith("coco:") for k in res["cka"]):
        ls = [l for l in ("L3", "L6", "L9", "L12", "P") if f"coco:{l}|ours_s1:{l}" in res["cka"]]
        L += ["", "COCO (rows) vs ours_s1 (columns), every layer pair:", "", "| coco \\ ours | " + " | ".join(ls) + " |",
              "|---|" + "---|" * len(ls)]
        for l1 in ls:
            L.append(f"| {l1} | " + " | ".join(fmt(res["cka"].get(f"coco:{l1}|ours_s1:{l2}")) for l2 in ls) + " |")
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("report", out / "report.md")
