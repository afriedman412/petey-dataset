"""Probe experiment, home half (2026-11-23): what the detector's backbone "sees". Writes the regions the box pools
features over (regions.json): every key value on the val and test pages of build f3b20fb1 (the scorer's units: a
grouped text value whole, choice boxes one by one), each marked found / missed by the manual-only seed-1 detector
(predictions/rfdetr_build_s1_all at its val cut 0.50, the scorer's own match), and negatives: same-size boxes moved
elsewhere on the same page, touching no key field and no ignored area, half over printed marks ("ink"), half over
near-blank paper ("blank"). Also counts the misses that have a box below the cut (a cut / ranking miss, not a sight
miss).

    venv/bin/python runs/training/probe_2026-11-23/probe_regions.py
"""
import collections, json, random
from pathlib import Path

import numpy as np
from PIL import Image

import petey_dataset as D
from petey_dataset.benchmark.score import IOU, drop_in_ignored, match, units, _unit_kinds

HERE = Path(__file__).parent
BUILD = D.ROOT / "runs/builds/f3b20fb1"
PRED = D.BENCHMARK / "predictions/rfdetr_build_s1_all"
CUT, LOW = 0.50, 0.05
TRIES = 30


def key_units(key):
    """The scorer's key units: {unit: rect}, {unit: kind}, and the args `match` takes (as in score_page)."""
    k_unit, k_vals, k_kind = units(key)
    k_rect = {f["id"]: f["rect"] for f in key.get("fields") or []}
    k_units = {**k_vals, **{f: r for f, r in k_rect.items() if k_kind[f] == "choice"}}
    return k_units, _unit_kinds(k_units, k_vals, k_unit, k_kind), k_unit, k_kind


def pred_units(pred):
    p_unit, p_vals, p_kind = units(pred)
    p_rect = {f["id"]: f["rect"] for f in pred.get("fields") or []}
    return {**p_vals, **{f: r for f, r in p_rect.items() if p_kind[f] == "choice"}}, p_unit, p_kind


def matched(key, pred):
    """{key unit} the prediction finds, by score_page's rule."""
    pred = drop_in_ignored(pred, key.get("ignored") or [])
    k_units, _, k_unit, k_kind = key_units(key)
    p_units, p_unit, p_kind = pred_units(pred)
    whole = tuple({u for u, n in collections.Counter(un[f] for f in kd if kd[f] != "choice").items() if n >= 2}
                  for un, kd in ((k_unit, k_kind), (p_unit, p_kind)))
    line = frozenset(f["id"] for f in key.get("fields") or [] if f.get("open"))
    return set(match(k_units, p_units, IOU, loose=False, whole=whole, line=line).values())


def touches(r, rs, pad=2.0):
    return any(r[0] - pad < q[2] and q[0] < r[2] + pad and r[1] - pad < q[3] and q[1] < r[3] + pad for q in rs)


def ink(gray, r, m):
    """Share of dark pixels inside page rect r (points) on the rendered page."""
    s, (ox, oy) = m["scale"], m["origin"]
    x0, y0, x1, y1 = (int(round((r[0] - ox) * s)), int(round((r[1] - oy) * s)),
                      int(round((r[2] - ox) * s)), int(round((r[3] - oy) * s)))
    a = gray[max(y0, 0):max(y1, y0 + 1), max(x0, 0):max(x1, x0 + 1)]
    return float((a < 160).mean()) if a.size else 0.0


if __name__ == "__main__":
    rng = random.Random(0)
    man = {m["pid"]: m for m in json.load((BUILD / "key_pages/manifest.json").open())}
    pages = [p for p in man if man[p]["side"] in ("val", "test") and (BUILD / f"key/{man[p]['side']}/{p}.json").exists()]
    regions, low_rescue, n_missed = [], collections.Counter(), collections.Counter()
    for i, pid in enumerate(sorted(pages)):
        m = man[pid]
        key = json.loads((BUILD / f"key/{m['side']}/{pid}.json").read_text())
        allp = json.loads((PRED / f"{pid}.json").read_text())["fields"] if (PRED / f"{pid}.json").exists() else []
        k_units, k_ukind, _, _ = key_units(key)
        if not k_units:
            continue
        found = matched(key, {"fields": [f for f in allp if f["score"] >= CUT], "groups": []})
        # a miss with a box below the cut: the same match over every box down to LOW, missed key units only
        low = matched({**key, "fields": key["fields"]}, {"fields": [f for f in allp if LOW <= f["score"] < CUT], "groups": []})
        for u, r in k_units.items():
            st = "found" if u in found else "missed"
            regions.append({"pid": pid, "side": m["side"], "rect": r, "role": "pos", "kind": k_ukind[u], "status": st,
                            **({"low": u in low} if st == "missed" else {})})
            if st == "missed":
                n_missed[m["side"]] += 1
                low_rescue[m["side"]] += u in low
        # negatives: each key unit's box moved somewhere it touches no key field / ignored area
        gray = np.asarray(Image.open(BUILD / f"key_pages/{pid}.jpg").convert("L"))
        W, H = m["pt"]
        taken = [f["rect"] for f in key["fields"]] + list(key.get("ignored") or [])
        for j, (u, r) in enumerate(k_units.items()):
            want = "ink" if j % 2 == 0 else "blank"
            w, h = r[2] - r[0], r[3] - r[1]
            if w >= W * 0.9 or h >= H * 0.9:
                continue
            for _ in range(TRIES):
                x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
                q = [x, y, x + w, y + h]
                if touches(q, taken):
                    continue
                k = ink(gray, q, m)
                if (want == "ink" and k >= 0.03) or (want == "blank" and k < 0.005):
                    regions.append({"pid": pid, "side": m["side"], "rect": [round(v, 2) for v in q], "role": "neg",
                                    "kind": k_ukind[u], "neg": want})
                    taken.append(q)
                    break
        if i % 200 == 0:
            print(i, len(regions), flush=True)
    json.dump({"build": "f3b20fb1", "detector": "rfdetr_build_s1_all", "cut": CUT,
               "pages": sorted({r["pid"] for r in regions}), "regions": regions}, (HERE / "regions.json").open("w"))
    c = collections.Counter((r["side"], r["role"], r.get("status") or r.get("neg")) for r in regions)
    for k in sorted(c):
        print(*k, c[k])
    for s in ("val", "test"):
        print(f"{s}: {n_missed[s]} missed, {low_rescue[s]} of them ({low_rescue[s] / max(n_missed[s], 1):.0%}) "
              f"have a box between {LOW} and the cut {CUT}")
