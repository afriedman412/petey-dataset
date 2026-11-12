"""Signature judge, step 1: one record per text field on every split-v2 form (Andrew, 2026-11-11: "box + text on all
four sides", "plenty of non-signature boxes", and the split everything else trains on). Page only: the blank's
printed words and the blueprint's boxes, no publisher metadata.

    label     1 signature / 0 not / None left out (why in label_src)
    side      train / val / test (runs/inventory/formats/v2/split.json; its leaky pages left out)
    ctx       words inside the box and on its four sides (nearest first, with gaps), what sits between, neighbour
              boxes on the line, and the page's signing words this box is nearest to

Labels: a hand-written mark from a batch that checked out (10-31 sweep 94%, Add / remove 96%, caption rule 90%,
Andrew's own Review-tab / printed-sheet marks, anything tagged checked) is a signature; initials are not (Andrew,
2026-11-11: signatures only). Left out: marks from the finder (78%), office-use (58%) and missing-field (76%) batches
unless checked, the fields the 11-09 sweep marked (27% right, reverted; ~1 in 4 is a real unmarked signature), and
fields Andrew ticked invalid. Andrew's sheet verdicts override all of that.

    venv/bin/python runs/signature_judge_2026-11-11/extract.py      -> fields.jsonl
"""
import json, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pymupdf
from petey_dataset.blueprints import blueprint_paths, working_path, load, resolve_blank, widgets, is_text, PRINTED_TAG

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
SWEEPS = ROOT / "runs" / "sweeps"
SPLIT = json.load(open(ROOT / "runs" / "inventory" / "formats" / "v2" / "split.json"))
LEAKY = {(b, p) for b, p in SPLIT["leaky_pages"]}
CUE = re.compile(r"sign|initial", re.I)
SIGNING = re.compile(r"^(sign|signs|signed|signer|signers|signature|signatures|signatory|signing|firma|x)$", re.I)
INITIALS = re.compile(r"initial", re.I)
TRUSTED = {"signature_sweep", "field_add", "light_caption", "review", "printed_sheet", "signature_check"}
REACH_X, REACH_Y, MAX_WORDS = 250.0, 60.0, 8


def _overrides() -> tuple[dict, set]:
    """Andrew's sheet verdicts {(bid, id): 1/0} and the fields he ticked invalid; the 11-09 sweep's fields by name."""
    ov, invalid = {}, set()
    for d in ["signature_model_2026-11-09/review50", "signature_check_2026-11-11", "signature_check_2026-11-11b"]:
        cards = {c["code"]: c for c in json.load(open(SWEEPS / d / "cards.json"))}
        for v in json.load(open(SWEEPS / d / "verdicts.json")):
            c = cards[v["code"]]
            if v.get("invalid"):
                invalid.add((c["bid"], c["id"]))
            elif v["verdict"] in ("yes", "no", "adj"):
                ov[(c["bid"], c["id"])] = int(v["verdict"] == "yes")
    return ov, invalid


def _swept() -> set:
    """(bid, field name) the 11-09 sweep marked and that were undone (no signing word, then the whole batch)."""
    out = set()
    for f in ["undo_nocue.json", "undo_all.json"]:
        for bid, lines in json.load(open(SWEEPS / "signature_model_2026-11-09" / f)).items():
            if isinstance(lines, list):
                out |= {(bid, ln.split(":")[0]) for ln in lines if "not printed" in ln}
    return out


OV, INVALID = _overrides()
SWEPT = _swept()


def label(bid: str, name: str, s: dict) -> tuple:
    fid = s.get("x_petey_id")
    if (bid, fid) in INVALID:
        return None, "invalid"
    if (bid, fid) in OV:
        return OV[(bid, fid)], "andrew"
    t = s.get(PRINTED_TAG)
    if t:
        if INITIALS.search(name) or INITIALS.search(str((s.get("x_petey_added") or {}).get("caption", ""))):
            return 0, "initials"
        if not isinstance(t, dict):
            return None, "printed_other"
        if t.get("checked"):
            return 1, "checked"
        if t.get("sweep") == "signature_model_2026-11-09":
            return None, "sweep_1109"
        src = t.get("source")
        if (s.get("x_petey_added") or {}).get("source") == "finder_signature":
            return None, "finder_signature"
        return (1, src) if src in TRUSTED else (None, src or "?")
    if (bid, name) in SWEPT:
        return None, "sweep_1109_undone"
    return 0, "unmarked"


def _vov(a, b) -> float:
    """Vertical overlap of two (x0, y0, x1, y1) as a share of the shorter."""
    o = min(a[3], b[3]) - max(a[1], b[1])
    return o / max(min(a[3] - a[1], b[3] - b[1]), 1e-3)


def _hov(a, b, pad=0.0) -> float:
    o = min(a[2] + pad, b[2]) - max(a[0] - pad, b[0])
    return o / max(min(a[2] - a[0], b[2] - b[0]), 1e-3)


def _between(r, w, boxes, side) -> bool:
    """Another box lies between box r and word w on that side."""
    for o in boxes:
        if o is r:
            continue
        if side in ("L", "R") and _vov(o, r) > 0.3:
            if side == "L" and w[2] <= o[0] + 1 and o[2] <= r[0] + 1:
                return True
            if side == "R" and r[2] <= o[0] + 1 and o[2] <= w[0] + 1:
                return True
        if side in ("A", "B") and _hov(o, r) > 0.3:
            if side == "A" and w[3] <= o[1] + 1 and o[3] <= r[1] + 1:
                return True
            if side == "B" and r[3] <= o[1] + 1 and o[3] <= w[1] + 1:
                return True
    return False


def _side(r, words, boxes) -> dict:
    x0, y0, x1, y1 = r
    out = {"I": [], "L": [], "R": [], "A": [], "B": []}
    for w in words:
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        if x0 - 1 <= cx <= x1 + 1 and y0 - 1 <= cy <= y1 + 1:
            out["I"].append((0.0, w)); continue
        if _vov(w, r) > 0.4:
            if w[2] <= x0 + 2 and x0 - w[2] < REACH_X:
                out["L"].append((x0 - w[2], w))
            elif w[0] >= x1 - 2 and w[0] - x1 < REACH_X:
                out["R"].append((w[0] - x1, w))
        elif _hov(w, r, pad=10) > 0.5 or (x0 - 10 <= cx <= x1 + 10):
            if w[3] <= y0 + 2 and y0 - w[3] < REACH_Y:
                out["A"].append((y0 - w[3], w))
            elif w[1] >= y1 - 2 and w[1] - y1 < REACH_Y:
                out["B"].append((w[1] - y1, w))
    res = {}
    for k, lst in out.items():
        lst.sort(key=lambda t: (t[0], t[1][0]))
        if k in ("A", "B") and lst:                      # the nearest printed line only, read left to right
            g0 = lst[0][0]
            lst = sorted([t for t in lst if t[0] <= g0 + 4], key=lambda t: t[1][0])
        lst = lst[:MAX_WORDS] if k != "I" else lst[:MAX_WORDS * 2]
        nearest = min(lst, key=lambda t: t[0]) if lst else None
        if k == "L":                                     # nearest words, read left to right
            lst = sorted(lst, key=lambda t: t[1][0])
        res[k] = {"text": " ".join(t[1][4] for t in lst), "gap": round(nearest[0], 1) if nearest else -1,
                  "blocked": bool(lst) and k != "I" and _between(r, nearest[1], boxes, k)}
        if lst and k != "I":                             # another box just past the words: whose caption is it?
            fg = _far(r, [t[1] for t in lst], boxes, k)
            res[k]["far_gap"] = None if fg is None else round(fg, 1)
    return res


FAR = {"A": 10.0, "B": 10.0, "L": 15.0, "R": 15.0}


def _far(r, ws, boxes, side):
    """The gap from the words on that side of box r to the nearest OTHER box beyond them, or None."""
    wx0, wy0 = min(w[0] for w in ws), min(w[1] for w in ws)
    wx1, wy1 = max(w[2] for w in ws), max(w[3] for w in ws)
    span = (wx0, wy0, wx1, wy1)
    best = None
    for o in boxes:
        if o is r or o == r:
            continue
        if side == "B" and _hov(o, span) > 0.3:
            g = o[1] - wy1
        elif side == "A" and _hov(o, span) > 0.3:
            g = wy0 - o[3]
        elif side == "L" and _vov(o, span) > 0.3:
            g = wx0 - o[2]
        elif side == "R" and _vov(o, span) > 0.3:
            g = o[0] - wx1
        else:
            continue
        if -3 <= g < FAR[side] and (best is None or g < best):
            best = g
    return best


def _dist(r, w) -> float:
    dx = max(r[0] - w[2], w[0] - r[2], 0.0)
    dy = max(r[1] - w[3], w[1] - r[3], 0.0)
    return (dx * dx + (2 * dy) ** 2) ** 0.5             # a line apart counts more than the same gap along the line


def one(bid: str) -> list:
    out = []
    try:
        P = blueprint_paths()
        bp = load(working_path(bid, P))
        blank = resolve_blank(bp)
        if not blank:
            return [{"bid": bid, "skip": "no blank"}]
        doc = pymupdf.open(blank)
    except Exception as e:
        return [{"bid": bid, "skip": repr(e)[:200]}]
    pages = {}
    for n, s in (bp.get("fields") or {}).items():
        if isinstance(s, dict):
            for w in widgets(s):
                if w.get("rect") and w.get("page"):
                    pages.setdefault(w["page"], []).append((n, s, tuple(w["rect"])))
    for pg, items in sorted(pages.items()):
        if (bid, pg) in LEAKY or pg > len(doc):
            continue
        page = doc[pg - 1]
        if page.rotation:
            out.append({"bid": bid, "page": pg, "skip": "rotated"}); continue
        pw, ph = page.rect.width, page.rect.height
        words = [w for w in page.get_text("words") if w[4].strip()]
        boxes = [r for _, _, r in items]
        cue_owner = {}
        for i, w in enumerate(words):
            if SIGNING.match(re.sub(r"[^A-Za-z]", "", w[4])):
                d = [(_dist(r, w), j) for j, r in enumerate(boxes)]
                if d:
                    cue_owner[i] = min(d)
        ys = sorted(r[1] for r in boxes)
        for j, (n, s, r) in enumerate(items):
            if not is_text(s):
                continue
            lab, src = label(bid, n, s)
            line = [o for o in boxes if o is not r and _vov(o, r) > 0.5]
            lft = [o for o in line if o[2] <= r[0] + 2]
            rgt = [o for o in line if o[0] >= r[2] - 2]
            near_l = max(lft, key=lambda o: o[2]) if lft else None
            near_r = min(rgt, key=lambda o: o[0]) if rgt else None
            own_cues = [i for i, (d, k) in cue_owner.items() if k == j]
            cue_d = min((_dist(r, words[i]) for i in cue_owner), default=999.0)
            nearest_cue_owned = bool(cue_owner) and min(cue_owner.items(), key=lambda t: _dist(r, words[t[0]]))[1][1] == j
            ctx = _side(r, words, boxes)
            ctx["nl"] = _side(near_l, words, boxes)["L"]["text"] if near_l else None
            ctx["nr"] = _side(near_r, words, boxes)["L"]["text"] if near_r else None
            ctx["nr_inside"] = _side(near_r, words, boxes)["B"]["text"] if near_r else None
            out.append({
                "bid": bid, "id": s.get("x_petey_id"), "name": n, "page": pg, "side": SPLIT["split"][bid],
                "group": SPLIT["group"].get(bid), "label": lab, "label_src": src,
                "rect": [round(v, 1) for v in r], "pw": pw, "ph": ph, "n_pages": len(doc),
                "n_boxes": len(boxes), "rank_y": ys.index(r[1]) / max(len(ys) - 1, 1),
                "gap_l": round(r[0] - near_l[2], 1) if near_l else None,
                "gap_r": round(near_r[0] - r[2], 1) if near_r else None,
                "n_line": len(line), "own_cues": len(own_cues), "cue_d": round(cue_d, 1),
                "nearest_cue_owned": nearest_cue_owned, "ctx": ctx,
            })
    return out


if __name__ == "__main__":
    bids = sorted(SPLIT["split"])
    if len(sys.argv) > 1:
        bids = bids[: int(sys.argv[1])]
    P = blueprint_paths()
    bids = [b for b in bids if b in P]
    n, c, skips = 0, Counter(), Counter()
    with open(HERE / "fields.jsonl", "w") as f, ProcessPoolExecutor(8) as ex:
        for i, recs in enumerate(ex.map(one, bids, chunksize=4)):
            for r in recs:
                if "skip" in r:
                    skips[r["skip"][:40]] += 1; continue
                f.write(json.dumps(r) + "\n"); n += 1
                c[(r["side"], r["label"], r["label_src"])] += 1
            if i % 250 == 0:
                print(f"{i}/{len(bids)} forms, {n} fields", flush=True)
    print("fields", n, "forms", len(bids))
    for k, v in sorted(c.items(), key=str):
        print(v, k)
    print("skips", dict(skips))
