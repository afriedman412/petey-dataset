"""The k-fold's scoring (Andrew, 2026-11-10): for each fold, the detector's predictions on its held-out key pages
(predictions/rfdetr_fold<k>_all from the box, cut CUT: the cut picked for the 1120 arm on val), fields found; then
the hybrid with THAT fold's supplementary models (runs/training/kfold_models/fold<k>, refit on the fold's training
forms) for the structure report. Per fold and pooled, with the mean and spread across folds. Beside each fold, on the held-out pages the published
baselines predicted (Gemini and GPT cover 87% of the key pages; they trained on none of ours, so they are a zero-shot
yardstick for typing, grouping and splits on the same pages: Andrew, 2026-11-10): the fold hybrid, Gemini, GPT,
FFDNet-L, light, same report lines.

    PYTHONPATH=<petey>:<petey>/eval venv/bin/python runs/training/kfold_eval.py [--folds 5] [--cut 0.4] [--no-hybrid]
Run from the petey repo (the hybrid imports flat_light / benchmark_light).
"""
import argparse, collections, json, statistics, subprocess, sys
from pathlib import Path

import petey_dataset as D
from petey_dataset.benchmark.score import report, score_page

T = Path(__file__).parent
PRED = D.BENCHMARK / "predictions"
folds = json.load((T / "v1" / "folds.json").open())


def f1(c):
    p = c["found_hit"] / c["found_found"] if c["found_found"] else 0.0; r = c["found_hit"] / c["found_key"] if c["found_key"] else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def score(name, pids):
    tot = collections.Counter(); miss = 0
    for pid in pids:
        f = PRED / name / f"{pid}.json"
        if not f.exists():
            miss += 1; pred = None
        else:
            pred = json.load(f.open())
        tot += score_page(json.load((D.KEY / f"{pid}.json").open()), pred)
    return tot, miss


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--cut", type=float, default=0.4)
    ap.add_argument("--no-hybrid", action="store_true")
    ap.add_argument("--models-dir", default="kfold_models", help="per-fold constants folder under runs/training (kfold_models_v2: key pages + detector boxes)")
    ap.add_argument("--suffix", default="_hybrid", help="hybrid output suffix (e.g. _hybrid_v2)")
    a = ap.parse_args()
    rows = []; pooled = collections.Counter(); pooled_h = collections.Counter()
    for k in range(a.folds):
        pids = folds[str(k)]["test_pids"]
        src = PRED / f"rfdetr_fold{k}_all"; dst = PRED / f"rfdetr_fold{k}"; dst.mkdir(exist_ok=True)
        n = 0
        for pid in pids:
            f = src / f"{pid}.json"
            if f.exists():
                d = json.load(f.open()); json.dump({"fields": [x for x in d["fields"] if x.get("score", 1) >= a.cut], "groups": []}, (dst / f"{pid}.json").open("w")); n += 1
        c, miss = score(f"rfdetr_fold{k}", pids); pooled += c
        F, P, R = f1(c)
        row = {"fold": k, "pages": len(pids), "predicted": n, "key_fields": c["found_key"], "F1": F, "P": P, "R": R}
        if not a.no_hybrid and n:
            pf = T / f"fold{k}_pids.json"; json.dump(pids, pf.open("w"))
            subprocess.run([sys.executable, str(T / "hybrid.py"), f"rfdetr_fold{k}", "--models", str(T / a.models_dir / f"fold{k}"),
                            "--pids", str(pf), "--suffix", a.suffix], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            ch, _ = score(f"rfdetr_fold{k}{a.suffix}", pids); pooled_h += ch
            row.update({"hybrid_F1": f1(ch)[0], "typed": ch["kind_right"] / max(ch["found_hit"], 1),
                        "grouped_F1": (lambda tp, fp, fn: 2 * tp / max(2 * tp + fp + fn, 1))(ch["group_tp"], ch["group_fp"], ch["group_fn"]),
                        "splits_R": ch["split_hit"] / max(ch["split_key"], 1)})
        rows.append(row)
        print(f"fold {k}: {len(pids)} pages ({n} predicted), {c['found_key']} key fields: fields found F1 {F:.1%} P {P:.1%} R {R:.1%}"
              + (f" | hybrid F1 {row['hybrid_F1']:.1%}, typed {row['typed']:.1%}, grouped {row['grouped_F1']:.1%}, splits R {row['splits_R']:.1%}" if "hybrid_F1" in row else ""), flush=True)
    # baselines on the same held-out pages (where they have a prediction), pooled over the folds
    base = {"fold hybrid": None, "gemini-4-argon": "gemini-4-argon", "gpt-6.1-sol": "gpt-6.1-sol", "ffdnet_l": "ffdnet_l", "light": "light"}
    if not a.no_hybrid:
        comp = collections.defaultdict(collections.Counter)
        for k in range(a.folds):
            pids = folds[str(k)]["test_pids"]
            shared = [p for p in pids if all((PRED / (d or f"rfdetr_fold{k}{a.suffix}") / f"{p}.json").exists() for d in base.values())]
            for lab, d in base.items():
                comp[lab] += score(d or f"rfdetr_fold{k}{a.suffix}", shared)[0]
        print(f"\non the held-out pages every method predicted ({comp['fold hybrid']['found_key']} key fields, pooled over folds):")
        print(f"  {'method':16s} {'fields F1':>10s} {'typed right':>12s} {'grouped F1':>11s} {'splits R':>9s}")
        for lab, c in comp.items():
            tp = c["group_tp"]; g = 2 * tp / max(2 * tp + c["group_fp"] + c["group_fn"], 1)
            print(f"  {lab:16s} {f1(c)[0]:10.1%} {c['kind_right'] / max(c['found_hit'], 1):12.1%} {g:11.1%} {c['split_hit'] / max(c['split_key'], 1):9.1%}")
    fs = [r["F1"] for r in rows if r["predicted"]]
    if fs:
        print(f"\nfields found F1 across folds: mean {statistics.mean(fs):.1%}, sd {statistics.pstdev(fs):.1%}, min {min(fs):.1%}, max {max(fs):.1%}; pooled {f1(pooled)[0]:.1%}")
    if pooled_h:
        print("pooled hybrid report:"); print("\n".join(report(pooled_h)))
    json.dump(rows, (T / f"kfold_results{a.suffix}.json").open("w"), indent=1)
