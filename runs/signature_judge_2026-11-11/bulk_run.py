"""The signature judge + Jev over a sample of bulk forms (Andrew, 2026-11-11: "run it over a selection of bulk forms
and let me see the edits"). Bulk forms are outside split v2, so the judge (fitted on its train side) never saw them.
Proposes only, writes no blueprint: every text field where judge + Jev disagree with the blueprint's hand-written mark
becomes a card on a review sheet ("mark as signature" / "unmark").

    venv/bin/python runs/signature_judge_2026-11-11/bulk_run.py [N forms]   -> bulk/{fields.jsonl, scores.json, jev.json, edits.json}
"""
import concurrent.futures as cf
import json, random, sys
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "bulk"
SEED = 20261111
A, T_CUT = 0.4, 0.45                     # weight on the judge, cut on the asked boxes (picked on val, jev_judge.py score)


def main(n_forms: int):
    import extract as E
    import train as T
    import jev_judge as J
    from petey_dataset.blueprints import blueprint_paths, working_path, load, PRINTED_TAG
    OUT.mkdir(exist_ok=True)
    P = blueprint_paths()
    bulk = sorted(b for b in P if b.startswith("bulk__"))
    random.Random(SEED).shuffle(bulk)
    forms = bulk[:n_forms]
    for b in forms:                      # extract.one reads the split side; bulk forms are their own side
        E.SPLIT["split"][b] = "bulk"
    recs = []
    with cf.ProcessPoolExecutor(8, initializer=_init, initargs=(forms,)) as ex:
        for rs in ex.map(E.one, forms, chunksize=2):
            recs += [r for r in rs if "skip" not in r]
    with open(OUT / "fields.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    m = json.load(open(HERE / "model.json"))
    X = T.matrix(recs, m["num_names"], np.array(m["mean"]), np.array(m["std"]), m["vocab"])
    p = T.prob(X, np.array(m["w"]), m["b"])
    scores = {f"{r['bid']}|{r['id']}": round(float(q), 4) for r, q in zip(recs, p)}
    json.dump(scores, open(OUT / "scores.json", "w"))
    print(f"{len(forms)} forms, {len(recs)} text fields, judge >= cut {sum(q >= m['cut'] for q in p)}", flush=True)

    ask = defaultdict(set)
    for r, q in zip(recs, p):
        near = any(J.SIG.search(r["ctx"][s]["text"]) and (s == "I" or r["ctx"][s]["gap"] < 20) for s in "ILRAB")
        if 0.05 <= q <= 0.95 or (near and q >= 0.02):
            ask[r["bid"]].add(r["id"])
    print(f"asking Jev about {sum(len(v) for v in ask.values())} boxes on {len(ask)} forms", flush=True)
    with cf.ProcessPoolExecutor(6) as ex:
        jobs = [j for js in ex.map(J.form_jobs, ask.items(), chunksize=2) for j in js]
    from petey.validate.jev_page import _key, ask_split, PRICE
    key, jev, tokens = _key(), {}, 0
    with httpx.Client() as client, cf.ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(ask_split, client, key, j[2], j[3]): j for j in jobs}
        for f in cf.as_completed(futs):
            j = futs[f]
            try:
                res = f.result()
            except Exception as e:
                print("ERROR", j[0], j[1], repr(e)[:200], flush=True)
                continue
            tokens += (res.get("usage") or {}).get("input_tokens", 0)
            for qid, fid in j[4].items():
                v = ((res.get("answers") or {}).get(qid) or {}).get("noul")
                if v is not None:
                    jev[f"{j[0]}|{fid}"] = v
    json.dump(jev, open(OUT / "jev.json", "w"))
    print(f"Jev: {len(jev)} answers, {tokens:,} tokens (~${tokens / 1e6 * PRICE:.2f})", flush=True)

    edits = []
    printed_now = {}
    for b in forms:
        bp = load(working_path(b, P))
        for n, s in (bp.get("fields") or {}).items():
            if isinstance(s, dict):
                printed_now[(b, s.get("x_petey_id"))] = bool(s.get(PRINTED_TAG))
    for r in recs:
        k = f"{r['bid']}|{r['id']}"
        q, j = scores[k], jev.get(k)
        sig = (A * q + (1 - A) * j >= T_CUT) if j is not None else q >= m["cut"]
        now = printed_now.get((r["bid"], r["id"]), False)
        if sig != now:
            edits.append({"bid": r["bid"], "id": r["id"], "name": r["name"], "page": r["page"], "rect": r["rect"],
                          "edit": "mark as signature" if sig else "unmark", "judge": q, "jev": j})
    json.dump(edits, open(OUT / "edits.json", "w"), indent=1)
    c = defaultdict(int)
    for e in edits:
        c[e["edit"]] += 1
    print(f"edits: {dict(c)} on {len({e['bid'] for e in edits})} forms; signatures already marked on these forms: "
          f"{sum(printed_now.values())}", flush=True)


def _init(forms):
    import extract as E
    for b in forms:
        E.SPLIT["split"][b] = "bulk"


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
