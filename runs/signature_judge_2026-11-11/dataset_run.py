"""The signature judge + Jev over the gold-standard forms (all of split v2), strictly to find signatures we missed or
marked wrongly (Andrew, 2026-11-11: "strictly to see if we missed anything in the gold standard data"). Not a score.

The judge is refitted five times, each copy leaving out a fifth of the format groups, and every field is scored by the
copy that never saw its form (the split-v2 judge saw the train side's labels, mistakes included). These copies are
throwaway: the judge for the typing step stays model.json. Proposes only; the sheets take Andrew's verdicts.

    venv/bin/python runs/signature_judge_2026-11-11/dataset_run.py score   -> gold/scores.json
    venv/bin/python runs/signature_judge_2026-11-11/dataset_run.py jev     -> gold/jev.json (resumes)
    venv/bin/python runs/signature_judge_2026-11-11/dataset_run.py edits   -> gold/edits.json
"""
import concurrent.futures as cf
import hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
OUT = HERE / "gold"
FOLDS, LAM = 5, 1e-5
A, T_CUT = 0.4, 0.45                     # judge weight and cut on the boxes Jev saw (picked on val, jev_judge.py)
INITIALS = re.compile(r"initial", re.I)


def fold_of(group: str) -> int:
    return int(hashlib.md5(str(group).encode()).hexdigest(), 16) % FOLDS


def score():
    import train as T
    OUT.mkdir(exist_ok=True)
    recs = [json.loads(l) for l in open(HERE / "fields.jsonl")]
    lab = [r for r in recs if r["label"] is not None]
    names = list(T.numeric(lab[0]))
    N = np.array([[T.numeric(r)[k] for k in names] for r in lab])
    mean, std = N.mean(0), N.std(0) + 1e-6
    del N
    df = Counter(t for r in lab for t in T.tokens(r))
    vocab = {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= T.MIN_DF))}
    X = T.matrix(recs, names, mean, std, vocab).tocsr()
    y = np.array([-1 if r["label"] is None else r["label"] for r in recs], float)
    fold = np.array([fold_of(r["group"]) for r in recs])
    p = np.zeros(len(recs))
    for k in range(FOLDS):
        tr = (fold != k) & (y >= 0)
        w, b = T.fit(X[tr], y[tr], LAM, 1.0)
        p[fold == k] = T.prob(X[fold == k], w, b)
        print(f"fold {k}: fitted on {int(tr.sum())} fields ({int(y[tr].sum())} signatures), scored {int((fold == k).sum())}", flush=True)
    labd = y >= 0
    cut, f1 = max(((c, T.prf(y[labd], p[labd], c)[2]) for c in np.arange(0.05, 0.96, 0.01)), key=lambda t: t[1])
    print(f"out-of-fold on the current labels: F1 {f1:.3f} at cut {cut:.2f}", flush=True)
    json.dump({"cut": float(cut), "p": {f"{r['bid']}|{r['id']}": round(float(q), 4) for r, q in zip(recs, p)}},
              open(OUT / "scores.json", "w"))


def jev():
    import jev_judge as J
    from petey.validate.jev_page import _key, ask_split, PRICE
    import httpx
    sc = json.load(open(OUT / "scores.json"))["p"]
    ask = defaultdict(set)
    for l in open(HERE / "fields.jsonl"):
        r = json.loads(l)
        q = sc.get(f"{r['bid']}|{r['id']}", 0.0)
        near = any(J.SIG.search(r["ctx"][s]["text"]) and (s == "I" or r["ctx"][s]["gap"] < 20) for s in "ILRAB")
        if 0.05 <= q <= 0.95 or (near and q >= 0.02):
            ask[r["bid"]].add(r["id"])
    path = OUT / "jev.json"
    got = json.loads(path.read_text()) if path.exists() else {}
    todo = {b: {i for i in ids if f"{b}|{i}" not in got} for b, ids in ask.items()}
    todo = {b: ids for b, ids in todo.items() if ids}
    print(f"Jev: {sum(len(v) for v in ask.values())} boxes on {len(ask)} forms, {sum(len(v) for v in todo.values())} still to ask",
          flush=True)
    with cf.ProcessPoolExecutor(6) as ex:
        jobs = [j for js in ex.map(J.form_jobs, todo.items(), chunksize=4) for j in js]
    print(f"{len(jobs)} requests", flush=True)
    key, tokens, errs = _key(), 0, 0
    with httpx.Client() as client, cf.ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(ask_split, client, key, j[2], j[3]): j for j in jobs}
        for i, f in enumerate(cf.as_completed(futs)):
            j = futs[f]
            try:
                res = f.result()
            except Exception as e:
                errs += 1
                print("ERROR", j[0], j[1], repr(e)[:200], flush=True)
                continue
            tokens += (res.get("usage") or {}).get("input_tokens", 0)
            for qid, fid in j[4].items():
                v = ((res.get("answers") or {}).get(qid) or {}).get("noul")
                if v is not None:
                    got[f"{j[0]}|{fid}"] = v
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} requests, {len(got)} answers, {tokens:,} tokens (~${tokens / 1e6 * PRICE:.2f})", flush=True)
                path.write_text(json.dumps(got))
    path.write_text(json.dumps(got))
    print(f"jev done: {len(got)} answers, {errs} errors, {tokens:,} tokens (~${tokens / 1e6 * PRICE:.2f})", flush=True)


def edits():
    from petey_dataset.blueprints import blueprint_paths, working_path, load, PRINTED_TAG, is_text
    import extract as E
    s = json.load(open(OUT / "scores.json")); sc, cut = s["p"], s["cut"]
    jv = json.loads((OUT / "jev.json").read_text())
    P = blueprint_paths()
    recs = [json.loads(l) for l in open(HERE / "fields.jsonl")]
    now = {}
    for b in sorted({r["bid"] for r in recs}):
        bp = load(working_path(b, P))
        for n, f in (bp.get("fields") or {}).items():
            if isinstance(f, dict):
                now[(b, f.get("x_petey_id"))] = (n, f)
    out, c = [], Counter()
    for r in recs:
        k = f"{r['bid']}|{r['id']}"
        cur = now.get((r["bid"], r["id"]))
        if not cur:
            continue
        n, f = cur
        if (r["bid"], r["id"]) in E.OV or (r["bid"], r["id"]) in E.INVALID:
            continue                                     # Andrew already judged it on a sheet
        q, j = sc.get(k, 0.0), jv.get(k)
        sig = (A * q + (1 - A) * j >= T_CUT) if j is not None else q >= cut
        t = f.get(PRINTED_TAG)
        if sig and not t and is_text(f):
            kind = "mark as signature"
        elif not sig and t:
            caption = str((f.get("x_petey_added") or {}).get("caption", ""))
            if INITIALS.search(n) or INITIALS.search(caption) or any(INITIALS.search(r["ctx"][x]["text"]) for x in "ILAB"):
                c["unmark skipped: initials"] += 1; continue
            if isinstance(t, dict) and t.get("checked"):
                c["unmark skipped: checked by Andrew"] += 1; continue
            kind = "unmark"
        else:
            continue
        c[kind] += 1
        out.append({"bid": r["bid"], "id": r["id"], "name": n, "page": r["page"], "rect": r["rect"], "edit": kind,
                    "judge": q, "jev": j, "side": r["side"],
                    "source": (t or {}).get("source") if isinstance(t, dict) else None})
    json.dump(out, open(OUT / "edits.json", "w"), indent=1)
    print(dict(c), "on", len({e["bid"] for e in out}), "forms")
    print("marks by side:", dict(Counter((e["edit"], e["side"]) for e in out)))
    print("unmarks by the mark's source:", dict(Counter(e["source"] for e in out if e["edit"] == "unmark")))


if __name__ == "__main__":
    {"score": score, "jev": jev, "edits": edits}[sys.argv[1]]()
