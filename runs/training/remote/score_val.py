"""On the box, between passes (train.py --score-val): a checkpoint's val-side predictions (predict.py's
<name>_all, every box down to 0.05, outlines beside the fields) scored with our scorer at each cut, the best cut's
fields-found F1 ("answers found": a key text group is one answer, found when its boxes are found and grouped) kept.

    PYTHONPATH=/data/ds ~/venv_build/bin/python score_val.py --pred <dir> --key <build>/key/val --out <json>
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import outlines as O  # noqa: E402

CUTS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]


def prf(c, pre):
    hit, found, key = c[f"{pre}_hit"], c[f"{pre}_found"], c[f"{pre}_key"]
    p = hit / found if found else 0.0
    r = hit / key if key else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def main():
    from petey_dataset.benchmark.score import score_page
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cuts", default=",".join(map(str, CUTS)))
    ap.add_argument("--pids", type=Path, help="score these page ids (a fold's valid pages); --key is then the key root with train / val / test")
    a = ap.parse_args()
    cuts = [float(x) for x in a.cuts.split(",")]
    if a.pids:
        pids = json.loads(a.pids.read_text())
        where = {}
        for side in ("train", "val", "test"):
            ix = a.key / side / "index.json"
            if ix.exists():
                for x in json.loads(ix.read_text()):
                    where[x["page_id"]] = a.key / side / f"{x['page_id']}.json"
        keys = {p: json.loads(where[p].read_text()) for p in pids if p in where}
    else:
        index = json.loads((a.key / "index.json").read_text())
        keys = {x["page_id"]: json.loads((a.key / f"{x['page_id']}.json").read_text()) for x in index}
    preds = {}
    for pid in keys:
        f = a.pred / f"{pid}.json"
        preds[pid] = json.loads(f.read_text()) if f.exists() else None
    missing = sum(p is None for p in preds.values())
    res = {}
    for cut in cuts:
        tot = collections.Counter()
        for pid, key in keys.items():
            p = preds[pid]
            tot.update(score_page(key, O.at_cut(p, cut) if p else None))
        f, pr, rc = prf(tot, "found")
        bf, bp, br = prf(tot, "box")
        res[cut] = {"f1": round(f, 4), "p": round(pr, 4), "r": round(rc, 4), "box_f1": round(bf, 4),
                    "split_r": round(tot["split_hit"] / max(tot["split_key"], 1), 4)}
    best = max(res, key=lambda c: res[c]["f1"])
    out = {"best_cut": best, **res[best], "by_cut": {str(c): v for c, v in res.items()}, "pages": len(keys),
           "missing": missing}
    a.out.write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "by_cut"}))


if __name__ == "__main__":
    main()
