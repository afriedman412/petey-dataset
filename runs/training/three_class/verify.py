"""Did the signature pass work? (Andrew, 2026-11-13: "we should verify the signature pass worked before doing the run".)
On the verification set (v1's publisher-label rows of the bulk forms Andrew validated), each publisher text box is
matched to his saved field (IoU 0.5) and the pass's call is checked against whether that field is hand-written
(x_petey_printed). Boxes with no matching field are left out. Initials count as hand-written in his labels; the pass
looks for signatures, so a missed initials box is shown apart.

    venv/bin/python runs/training/three_class/verify.py   -> verify.txt
"""
import json, re, sys
from collections import Counter
from pathlib import Path
from petey_dataset.blueprints import blueprint_paths, working_path, load, widgets, PRINTED_TAG

HERE = Path(__file__).parent
T = HERE.parent
sys.path.insert(0, str(T / "bulk_screen_2026-11-12"))
import label_quality as LQ   # noqa: E402

if __name__ == "__main__":
    sig = json.load(open(HERE / "check_signatures.json"))
    P = blueprint_paths()
    validated = {b for b in json.load(open(T.parent / "inventory/formats/v2/split_additions_2026-11-12.json"))
                 if b.startswith("bulk__")}   # the 156 Andrew validated; the other 44 bulk forms are unchecked
    c = Counter(); fps, fns = [], []
    for l in open(T / "v1/labels/wild.jsonl"):
        r = json.loads(l)
        bid = "bulk__" + r["form"].split("__", 1)[1]
        if bid not in validated or r["negative"]:
            continue
        bp = load(working_path(bid, P))
        real = []
        for n, s in (bp.get("fields") or {}).items():
            if isinstance(s, dict):
                for w in widgets(s):
                    if w.get("rect") and w.get("page") == r["page"]:
                        real.append((w["rect"], (n, bool(s.get(PRINTED_TAG)))))
        sc, (ox, oy) = r["scale"], r["origin"]
        pub = [[x0 / sc + ox, y0 / sc + oy, x1 / sc + ox, y1 / sc + oy] for (x0, y0, x1, y1), _k in r["boxes"]]
        marked = set(sig.get(r["pid"], []))
        pairs = sorted(((LQ.iou(p, rr), i, jj) for i, p in enumerate(pub) for jj, (rr, _) in enumerate(real)), reverse=True)
        used_p, used_r = set(), set()
        for v, i, jj in pairs:
            if v < 0.5: break
            if i in used_p or jj in used_r: continue
            used_p.add(i); used_r.add(jj)
            if r["boxes"][i][1] != "text": continue
            name, hand = real[jj][1]
            call = i in marked
            ini = bool(re.search(r"initial", name, re.I))
            c[("tp" if call and hand else "fp" if call else ("fn_initials" if ini else "fn") if hand else "tn")] += 1
            if call and not hand and len(fps) < 15: fps.append(f"{bid} p{r['page']} {name}")
            if hand and not call and not ini and len(fns) < 15: fns.append(f"{bid} p{r['page']} {name}")
    tp, fp, fn, fni = c["tp"], c["fp"], c["fn"], c["fn_initials"]
    P_, R_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    out = [f"verification set: {sum(c.values())} publisher text boxes matched to Andrew's fields; hand-written in his "
           f"labels: {tp + fn + fni} ({fni} of them initials)",
           f"signatures marked {tp + fp}: right {tp}, wrong {fp}  -> precision {P_:.1%}",
           f"signatures found {tp} of {tp + fn} (initials left out) -> recall {R_:.1%}; F1 {2 * P_ * R_ / max(P_ + R_, 1e-9):.1%}",
           f"before the pass these {tp + fn} would all have been labelled text",
           "wrong: " + "; ".join(fps), "missed: " + "; ".join(fns)]
    (HERE / "verify.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
