"""Tag the fields the publishers missed with FFDNet-L's boxes (Andrew, 2026-11-12: "if we are going to run a detector
we might as well just tag the fields"; FFDNet is fine now that the detector starts from COCO). Calibrated on the 156
bulk forms Andrew validated: each FFDNet box with no publisher box under it (under half of it covered) is added at a
confidence cut, and the combined labels are scored against the validated blueprint (IoU 0.5), against the publisher
labels alone. FFDNet's boxes: runs/training/remote_out/ffd_boxes.jsonl (the 11-09 pass, export pixels).

    venv/bin/python runs/training/bulk_screen_2026-11-12/ffd_tagging.py   -> ffd_tagging.txt
"""
import json
from collections import defaultdict
from pathlib import Path
import label_quality as LQ
from petey_dataset.blueprints import blueprint_paths, working_path, load, widgets
from petey_dataset import verdicts as V

HERE = Path(__file__).parent
RUNS = HERE.parents[1]
CUTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def covered(a, b):
    """Share of box a inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)


if __name__ == "__main__":
    P = blueprint_paths()
    rows = defaultdict(list)
    for l in open(RUNS / "training/v1/labels/wild.jsonl"):
        r = json.loads(l); rows[r["form"].split("__", 1)[1]].append(r)
    want = set()
    pages = []                                            # (publisher boxes pt, ffd candidates [(box pt, score)], real)
    for b in sorted(x for x in P if x.startswith("bulk__")):
        p = working_path(b, P); bp = load(p)
        if not V.structure_ok(V.load_verdicts(b), p, bp):
            continue
        real = defaultdict(list)
        for s in (bp.get("fields") or {}).values():
            if isinstance(s, dict):
                for w in widgets(s):
                    if w.get("rect") and w.get("page"):
                        real[w["page"]].append((w["rect"], None))
        for r in rows.get(b.split("__", 1)[1], []):
            want.add(r["pid"]); pages.append((r, real.get(r["page"], [])))
    ffd = {}
    for l in open(RUNS / "training/remote_out/ffd_boxes.jsonl"):
        d = json.loads(l)
        if d["pid"] in want:
            ffd[d["pid"]] = d["boxes"]
    out = [f"{len(pages)} pages of the validated bulk forms, {sum(1 for r, _ in pages if r['pid'] in ffd)} with FFDNet boxes"]
    for cut in (None,) + CUTS:
        tp = fp = fn = add = add_ok = 0
        for r, real in pages:
            sc, (ox, oy) = r["scale"], r["origin"]
            to_pt = lambda q: [q[0] / sc + ox, q[1] / sc + oy, q[2] / sc + ox, q[3] / sc + oy]   # noqa: E731
            pub = [to_pt(q) for q, _k in r["boxes"]]
            extra = []
            if cut is not None:
                for x0, y0, x1, y1, s, _c in ffd.get(r["pid"], []):
                    q = to_pt([x0, y0, x1, y1])
                    if s >= cut and not any(covered(q, u) >= 0.5 or covered(u, q) >= 0.5 for u in pub):
                        extra.append(q)
            up, ur = LQ.match(pub, real)
            ue, ur2 = LQ.match(extra, [x for j, x in enumerate(real) if j not in ur])
            add += len(extra); add_ok += len(ue)
            tp += len(up) + len(ue); fp += (len(pub) - len(up)) + (len(extra) - len(ue)); fn += len(real) - len(ur) - len(ur2)
        Pp, Rr = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        name = "publisher labels alone" if cut is None else f"+ FFDNet at {cut:.1f}"
        tail = "" if cut is None else f"   added {add}, of them real fields {add_ok} ({add_ok / max(add, 1):.0%})"
        out.append(f"{name:24} P {Pp:.1%}  R {Rr:.1%}  F1 {2 * Pp * Rr / (Pp + Rr):.1%}{tail}")
    (HERE / "ffd_tagging.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
