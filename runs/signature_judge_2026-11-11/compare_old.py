"""The old printed model (petey/validate/printed_model.py, CUT 0.85) on the same val / test fields as the judge."""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pymupdf
from petey_dataset.blueprints import blueprint_paths, working_path, load, resolve_blank, widgets
from petey.validate import printed_model as pm
HERE = Path(__file__).parent
def one(item):
    bid, want = item
    P = blueprint_paths(); bp = load(working_path(bid, P)); doc = pymupdf.open(resolve_blank(bp))
    boxes = defaultdict(list)
    for n, s in (bp.get("fields") or {}).items():
        if isinstance(s, dict):
            for w in widgets(s):
                if w.get("rect") and w.get("page"):
                    boxes[w["page"]].append({"rect": w["rect"], "code": s.get("x_petey_id") or n})
    out = {}
    for pg in {p for _, p in want}:
        page = doc[pg - 1]; words = page.get_text("words"); bx = boxes[pg]
        for b in bx:
            if (b["code"], pg) in want:
                out[b["code"]] = pm.score(b, words, bx, (page.rect.width, page.rect.height))
    return bid, out
if __name__ == "__main__":
    sc = [json.loads(l) for l in open(HERE / "scores.jsonl")]
    want = defaultdict(set)
    for r in sc: want[r["bid"]].add((r["id"], r["page"]))
    old = {}
    with ProcessPoolExecutor(8) as ex:
        for bid, o in ex.map(one, want.items(), chunksize=4):
            for k, v in o.items(): old[(bid, k)] = v
    for side in ("val", "test"):
        for name, key, cut in (("judge", "p", json.load(open(HERE / "model.json"))["cut"]), ("old", None, pm.CUT)):
            tp = fp = fn = 0
            for r in sc:
                if r["side"] != side: continue
                q = r["p"] if key else (old.get((r["bid"], r["id"])) or 0.0)
                hit = q >= cut
                tp += hit and r["label"] == 1; fp += hit and r["label"] == 0; fn += (not hit) and r["label"] == 1
            P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            print(f"{side:4} {name:5} P {P:.3f} R {R:.3f} F1 {2*P*R/max(P+R,1e-9):.3f}  tp {tp} fp {fp} fn {fn}")
    json.dump({f"{b}|{k}": v for (b, k), v in old.items()}, open(HERE / "old_scores.json", "w"))
