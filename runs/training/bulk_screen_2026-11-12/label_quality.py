"""Are the publishers' own fields good enough as training labels? (Andrew, 2026-11-12.) The 156 bulk forms Andrew
validated started as exactly those labels: per page, the training export's publisher boxes (v1/labels/wild.jsonl,
pixels back to points) against the validated blueprint's boxes, matched at IoU >= 0.5. Precision = publisher boxes
that are real fields; recall = real fields a publisher box covers. Missed fields by kind and by how they got in.

    venv/bin/python runs/training/bulk_screen_2026-11-12/label_quality.py   -> label_quality.txt
"""
import json
from collections import Counter, defaultdict
from pathlib import Path
from petey_dataset.blueprints import blueprint_paths, working_path, load, widgets, is_printed
from petey_dataset import verdicts as V

HERE = Path(__file__).parent
RUNS = HERE.parents[1]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(pub, real):
    pairs = sorted(((iou(p, r), i, j) for i, p in enumerate(pub) for j, (r, _) in enumerate(real)), reverse=True)
    used_p, used_r = set(), set()
    for v, i, j in pairs:
        if v < 0.5:
            break
        if i not in used_p and j not in used_r:
            used_p.add(i); used_r.add(j)
    return used_p, used_r


if __name__ == "__main__":
    P = blueprint_paths()
    rows = defaultdict(list)
    for l in open(RUNS / "training/v1/labels/wild.jsonl"):
        r = json.loads(l)
        rows[r["form"].split("__", 1)[1]].append(r)
    tp = fp = fn = 0
    miss_kind, miss_how, extra_kind = Counter(), Counter(), Counter()
    per_form = []
    forms = 0
    for b in sorted(x for x in P if x.startswith("bulk__")):
        p = working_path(b, P)
        bp = load(p)
        if not V.structure_ok(V.load_verdicts(b), p, bp):
            continue
        forms += 1
        real_by_page = defaultdict(list)
        for s in (bp.get("fields") or {}).values():
            if not isinstance(s, dict):
                continue
            kind = "printed" if is_printed(s) else ("choice" if (s.get("widgets") or (s.get("widget") or {}).get("widget_type") in ("checkbox", "radiobutton")) else "text")
            how = (s.get("x_petey_added") or {}).get("source") or ("added in review" if s.get("x_petey_added") else "publisher")
            for w in widgets(s):
                if w.get("rect") and w.get("page"):
                    real_by_page[w["page"]].append((w["rect"], (kind, how)))
        f_tp = f_fp = f_fn = 0
        for r in rows.get(b.split("__", 1)[1], []):
            sc, (ox, oy) = r["scale"], r["origin"]
            pub = [[x0 / sc + ox, y0 / sc + oy, x1 / sc + ox, y1 / sc + oy] for (x0, y0, x1, y1), _k in r["boxes"]]
            real = real_by_page.get(r["page"], [])
            up, ur = match(pub, real)
            f_tp += len(up); f_fp += len(pub) - len(up); f_fn += len(real) - len(ur)
            for j, (_, (kind, how)) in enumerate(real):
                if j not in ur:
                    miss_kind[kind] += 1; miss_how[how] += 1
            for i, (_, k) in enumerate(r["boxes"]):
                if i not in up:
                    extra_kind[k] += 1
        tp += f_tp; fp += f_fp; fn += f_fn
        per_form.append((b, f_tp, f_fp, f_fn))
    P_, R_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    clean = sum(1 for _, a, b_, c in per_form if b_ == 0 and c == 0)
    bad = sorted(per_form, key=lambda t: -(t[2] + t[3]))[:12]
    out = [f"{forms} validated bulk forms, their exported pages",
           f"publisher boxes that are real fields (precision) {P_:.1%}; real fields with a publisher box (recall) {R_:.1%}; "
           f"F1 {2 * P_ * R_ / (P_ + R_):.1%}   (tp {tp}, publisher boxes not fields {fp}, fields with no publisher box {fn})",
           f"forms with labels exactly right: {clean} of {forms}",
           f"fields missing from the publisher labels, by kind: {dict(miss_kind)}",
           f"  by how they got into the blueprint: {dict(miss_how.most_common(8))}",
           f"publisher boxes that aren't fields, by kind: {dict(extra_kind)}",
           "forms with the most disagreement (form, right, extra, missing):"]
    out += [f"  {b} {a} {c_} {d}" for b, a, c_, d in bad]
    (HERE / "label_quality.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
