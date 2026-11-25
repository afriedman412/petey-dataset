"""Score a system's pages against the flat-structure benchmark's key (`benchmark_key.py`). Predictions come in the
key's own shape, one JSON a page named by its page id, field ids of the system's choosing:

    {"fields": [{"id", "rect": [x0, y0, x1, y1], "kind": "text" | "choice" | "printed"}],   points, top left origin
     "groups": [[field id, ...]]}                  fields that make one answer (option group boxes, a split value)

A page with no prediction file scores as an empty prediction.

Four scores (Andrew, 2026-10-30: "we are only scoring on identifying fields, typing them correctly, grouping them,
combining splits"; not blocks or grids):

    fields found      a field is a choice box, or a text answer: a group of text fields taken whole (a Split Field,
                      a date in three boxes), else one text field (a comb drawn as one box). Printed fields
                      (signatures, initials, printed names; 2026-10-31) are text answers of their own type. Values graded whole
                      (2026-10-29): found and key fields match when their boxes (around all their parts) overlap by
                      `IOU` or more (intersection over union), one to one, best overlaps first, whatever their kind;
                      so a comb, a date in three boxes and one box over the whole date are the same answer. A key
                      text field the page draws no box of its own around (marked `open` by the key builder, cells.py:
                      on an underline, in open space, sharing a box) also matches a single found box covering the
                      same stretch of its line whatever the heights (`on_line`; 2026-11-20, agreed 2026-11-16:
                      nothing on the page sets its height). The 11-02 looser tests (one box mostly inside the other,
                      a shared line for any field) are retired; the plain overlap count is reported alongside
    boxes found       beside fields found (2026-11-14, Andrew: "let's encode this as part of the regular scoring"):
                      every field on its own, groups ignored on both sides, so whether boxes were joined into one
                      answer neither earns nor costs anything; a date's three boxes found loose all count, one key
                      box handed in as joined pieces costs the extra pieces
    typed right      text / choice / printed right, of the fields found; and a line a type, found and typed it
                      end to end (precision over the system's fields of that type, recall over the key's)
    text groups       (2026-11-24, combs split into their boxes and grouped): B-cubed and exact groups over the key's
                      text and printed boxes found as boxes, each box labelled by its key text group and by the
                      found group of the box that found it; choice groups stay apart ("a different type of logic")
    grouped           option groups (docs/GROUPING_METRICS.md; 2026-11-20): B-cubed (the headline), joins (MUC) and
                      exact groups, each over the boxes found as choice boxes and with finding (missed boxes left
                      alone, unmatched boxes junk); by group size, joins by distance, boxes proximity misleads. The
                      older pairs score is kept: pairs of the key's choice boxes found as choice boxes, grouped alike
                      or not (precision / recall)
    splits combined   recall: the key's text values of two or more fields found whole; precision: the system's
                      combinations of two or more text fields that are a key value

What a grouping is (option group, date, address) is not graded (2026-10-30).

Publisher cap (2026-11-25, Andrew; petey/docs/PLAN_FOLD_STRATIFICATION_2026-11-25.md): a few publishers hold a large
share of some sides' pages (USCIS 400 pages, IRS 256) and swing the score. Beside the plain scores, the headline is
reported with each publisher counting at most PUBLISHER_CAP pages' worth: a page's counts are weighted so that its
publisher's pages in the scored set add up to min(pages, PUBLISHER_CAP), shared equally among the publisher's forms
and within a form equally among its pages (`publisher_weights`). Publishers from runs/hand_review/form_about.json; a
form with none is its own. On the first three folds this took the fold-to-fold range of answers found from 5.6 to
1.2 points. The plain score answers "how well on this collection", the capped one "how well on a typical publisher's
form"; both are reported.

Ignored areas (2026-11-03): where the key leaves fields out (petey_dataset.ignored_fields: stacked in one open area with
no printed line between them), a system's boxes lying mostly (`IGNORED_SHARE`) inside those fields' boxes are left
out too, so no method gains or loses there.

    PYTHONPATH=. venv/bin/python eval/benchmark_score.py <predictions dir> [--key runs/benchmark/key] [--iou 0.5]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Optional

import petey_dataset as D

KEY = D.KEY            # the dataset's key (not beside this module: it moved into the package on 2026-11-05)
IOU = 0.5
IGNORED_SHARE = 0.5
SIZE_BANDS = ((3, "2"), (6, "3-5"), (10, "6-9"), (math.inf, "10+"))         # boxes in a group, upper bound excluded
GAP_BANDS = ((1, "<1"), (3, "1-3"), (10, "3-10"), (math.inf, "10+"))        # a join's gap in checkbox heights
PUBLISHER_CAP = 20                                                          # pages' worth a publisher counts at most


def iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter)


def _inside(a, b) -> bool:
    """Most (80%) of the smaller box inside the larger, the smaller at least a fifth of the larger."""
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])  # noqa: E731
    s, big = sorted((area(a), area(b)))
    return s > 0 and inter / s >= 0.8 and s / big >= 0.2


def _same_line(a, b) -> bool:
    """Half their joint width shared, and each box's middle inside the other's height."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) / max(max(a[2], b[2]) - min(a[0], b[0]), 1e-9)
    ma, mb = (a[1] + a[3]) / 2, (b[1] + b[3]) / 2
    return w >= 0.5 and (b[1] <= ma <= b[3] or a[1] <= mb <= a[3])


LINE_WIDTH = 0.8       # an open-line key field: the found box shares this much of the wider one's width ...
LINE_HEIGHT = 0.5      # ... and overlaps it by this much of the shorter one's height


def on_line(key, found) -> bool:
    """The open-line test (2026-11-20, agreed 2026-11-16): the two boxes cover the same stretch of the line, whatever
    their heights; the height check keeps a box on the line above or below out."""
    w = min(key[2], found[2]) - max(key[0], found[0])
    h = min(key[3], found[3]) - max(key[1], found[1])
    return (w >= LINE_WIDTH * max(key[2] - key[0], found[2] - found[0])
            and h >= LINE_HEIGHT * min(key[3] - key[1], found[3] - found[1]))


def overlap(a, b, at: float = IOU, loose: bool = True, line: bool = False) -> float:
    """`iou`, or `at` (a match, ranked below every true overlap match) when the boxes fall short of `at` but pass a
    looser test: `line`, the open-line test (key `a` marked `open`: on an underline or in open space, where nothing on
    the page sets a field's height; the scorer's rule since 2026-11-20), or `loose`, one box mostly inside the other or
    the two sharing a line (2026-11-02, question 15; retired from the scorer 2026-11-20, kept for the small models'
    training labels, eval/type_train.py and its kin)."""
    v = iou(a, b)
    if v >= at:
        return v
    return at if (line and on_line(a, b)) or (loose and (_inside(a, b) or _same_line(a, b))) else v


def match(keys: dict[str, list], found: dict[str, list], at: float, loose: bool = True,
          whole: tuple = ((), ()), line: frozenset = frozenset()) -> dict[str, str]:
    """{found id: key id}, one to one, best overlaps first, `overlap` >= `at` (`loose=False`: no inside / same-line
    test); `line`: the key ids marked open, matched by the open-line test too. Values made of several fields (`whole`:
    the key's, the system's) match by plain iou only: one part of a date inside the date's area, or two answers joined
    over one, is not the value."""
    pairs = sorted(((overlap(kr, fr, at, loose and k not in whole[0] and f not in whole[1],
                             k in line and f not in whole[1]), f, k)
                    for f, fr in found.items() for k, kr in keys.items()
                    if fr[0] < kr[2] and kr[0] < fr[2] and fr[1] < kr[3] and kr[1] < fr[3]), reverse=True)
    out, used = {}, set()
    for v, f, k in pairs:
        if v < at:
            break
        if f in out or k in used:
            continue
        out[f] = k
        used.add(k)
    return out


def _union(rs: list) -> list:
    return [min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs)]


KINDS = ("text", "choice", "printed")


def units(page: dict) -> tuple[dict[str, str], dict[str, list], dict[str, str]]:
    """(field -> unit, text value -> its box, field -> kind). A unit is a group (its fields' kinds decide: the text
    and printed fields of a group make one value, its choice boxes one option group), or a field alone."""
    kind = {f["id"]: f.get("kind") or "text" for f in page.get("fields") or []}
    rect = {f["id"]: f["rect"] for f in page.get("fields") or []}
    unit = {f: f for f in kind}
    for k, g in enumerate(page.get("groups") or []):
        for f in g:
            if f in kind:
                unit[f] = f"g{k}{'c' if kind[f] == 'choice' else 't'}"   # mixed: its text and its choices apart
    values = collections.defaultdict(list)
    for f, u in unit.items():
        if kind[f] != "choice":
            values[u].append(rect[f])
    return unit, {u: _union(rs) for u, rs in values.items()}, kind


def drop_in_ignored(pred: dict, areas: list) -> dict:
    """The prediction without its boxes lying mostly inside the key's ignored areas (and without them in its groups)."""
    if not areas:
        return pred
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])  # noqa: E731
    cut = lambda r, q: area([max(r[0], q[0]), max(r[1], q[1]), min(r[2], q[2]), min(r[3], q[3])])  # noqa: E731
    inside = lambda r: area(r) > 0 and sum(cut(r, q) for q in areas) >= IGNORED_SHARE * area(r)  # noqa: E731
    gone = {f["id"] for f in pred.get("fields") or [] if inside(f["rect"])}
    if not gone:
        return pred
    return {**pred, "fields": [f for f in pred["fields"] if f["id"] not in gone],
            "groups": [g for g in ([f for f in g if f not in gone] for g in pred.get("groups") or []) if len(g) >= 2]}


def score_page(key: dict, pred: Optional[dict], at: float = IOU) -> collections.Counter:
    pred = drop_in_ignored(pred or {}, key.get("ignored") or [])
    c = collections.Counter()
    k_unit, k_vals, k_kind = units(key)
    p_unit, p_vals, p_kind = units(pred)
    k_rect = {f["id"]: f["rect"] for f in key.get("fields") or []}
    p_rect = {f["id"]: f["rect"] for f in pred.get("fields") or []}
    # the units found: text values whole, choice boxes one by one; matched whatever their kind
    k_units = {**k_vals, **{f: r for f, r in k_rect.items() if k_kind[f] == "choice"}}
    p_units = {**p_vals, **{f: r for f, r in p_rect.items() if p_kind[f] == "choice"}}
    k_ukind = _unit_kinds(k_units, k_vals, k_unit, k_kind)
    p_ukind = _unit_kinds(p_units, p_vals, p_unit, p_kind)
    whole = tuple({u for u, n in collections.Counter(un[f] for f in kd if kd[f] != "choice").items() if n >= 2}
                  for un, kd in ((k_unit, k_kind), (p_unit, p_kind)))          # values of two or more fields
    line = frozenset(f["id"] for f in key.get("fields") or [] if f.get("open"))      # open-line fields (cells.py)
    m = match(k_units, p_units, at, loose=False, whole=whole, line=line)          # found unit -> key unit
    c["found_key"], c["found_found"], c["found_hit"] = len(k_units), len(p_units), len(m)
    c["found_hit_iou"] = len(match(k_units, p_units, at, loose=False))   # plain overlap, reported alongside
    c["box_key"], c["box_found"] = len(k_rect), len(p_rect)
    c["box_hit"] = len(match(k_rect, p_rect, at, loose=False, line=line))                          # groups ignored
    c["kind_right"] = sum(p_ukind[f] == k_ukind[k] for f, k in m.items())
    for t in KINDS:
        c[f"type_{t}_key"] = sum(v == t for v in k_ukind.values())
        c[f"type_{t}_found"] = sum(v == t for v in p_ukind.values())
        c[f"type_{t}_hit"] = sum(p_ukind[f] == k_ukind[k] == t for f, k in m.items())

    # grouping (option groups), over the key's choice boxes found as choice boxes
    k_grp = {f: k_unit[f] for f in k_rect if k_kind[f] == "choice"}
    p_grp = {k: p_unit[f] for f, k in m.items() if k in k_grp and p_ukind[f] == "choice"}   # key box -> found unit
    seen = sorted(x for x in k_grp if x in set(m.values()))
    for i, a in enumerate(seen):
        for b in seen[i + 1:]:
            they = k_grp[a] == k_grp[b] and k_grp[a] != a
            we = a in p_grp and b in p_grp and p_grp[a] == p_grp[b]
            c["group_tp"] += they and we
            c["group_fp"] += we and not they
            c["group_fn"] += they and not we
    k_groups = collections.defaultdict(set)
    for f, u in k_grp.items():
        if u != f:
            k_groups[u].add(f)
    p_size = collections.Counter(u for f, u in p_unit.items() if p_kind[f] == "choice")
    c["group_key"] = len(k_groups)
    for fs in k_groups.values():
        us = {p_grp.get(f) for f in fs}
        if len(us) == 1 and None not in us:
            c["group_exact"] += p_size[us.pop()] == len(fs)
    c.update(_group_scores(k_grp, p_grp, k_rect, junk={f: p_unit[f] for f in p_rect if p_kind[f] == "choice"
                                                         and not (f in m and m[f] in k_grp)}))

    # text grouping (2026-11-24, PLAN_GROUPING step 3: combs, dates / phones / IDs in boxes; choice groups apart):
    # B-cubed and exact groups over the key's text and printed boxes found as boxes, groups ignored in the matching
    bm = match(k_rect, p_rect, at, loose=False, line=line)                       # found box -> key box
    k_txt = {f: k_unit[f] for f in k_rect if k_kind[f] != "choice"}
    p_txt = {k: p_unit[f] for f, k in bm.items() if k in k_txt and p_kind[f] != "choice"}
    t_size = collections.Counter(k_txt.values())
    c["txt_key_boxes"] = sum(1 for f in k_txt if t_size[k_txt[f]] >= 2)
    c["txt_key_groups"] = sum(1 for u, n in t_size.items() if n >= 2)
    c.update(_cluster_counts({f: k_txt[f] for f in p_txt}, p_txt, "txt_", key_size=t_size))

    # combining splits: the key's text values of two or more fields, found whole (a found value over the same area:
    # its parts combined, or one box over the whole); the found combinations that are a key value
    k_parts = collections.Counter(k_unit[f] for f in k_rect if k_kind[f] != "choice")
    p_parts = collections.Counter(p_unit[f] for f in p_rect if p_kind[f] != "choice")
    k_split = {u for u, n in k_parts.items() if n >= 2}
    p_split = {u for u, n in p_parts.items() if n >= 2}
    c["split_key"], c["split_found"] = len(k_split), len(p_split)
    c["split_hit"] = sum(1 for f, k in m.items() if k in k_split and p_ukind[f] != "choice")
    c["split_found_hit"] = sum(1 for f in p_split if f in m and k_ukind[m[f]] != "choice")
    return c


def _band(x: float, bands: tuple) -> str:
    return next(name for top, name in bands if x < top)


def _gap(a, b) -> float:
    """The gap between two boxes in checkbox heights (the mean of their shorter sides); 0 when they touch."""
    dx = max(0.0, b[0] - a[2], a[0] - b[2])
    dy = max(0.0, b[1] - a[3], a[1] - b[3])
    unit = (min(a[2] - a[0], a[3] - a[1]) + min(b[2] - b[0], b[3] - b[1])) / 2
    return math.hypot(dx, dy) / max(unit, 1e-9)


def _centre_dist(a, b) -> float:
    return math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)


def _joins(ids: list, rect: dict) -> list[tuple[str, str, float]]:
    """A group's joins: the shortest links that tie it together (its minimum spanning tree, Prim), with their gaps."""
    best = {i: (_gap(rect[ids[0]], rect[i]), ids[0]) for i in ids[1:]}
    out = []
    while best:
        i = min(best, key=lambda j: best[j][0])
        g, j = best.pop(i)
        out.append((j, i, g))
        for k in best:
            if (g2 := _gap(rect[i], rect[k])) < best[k][0]:
                best[k] = (g2, i)
    return out


def _cluster_counts(key_of: dict, found_of: dict, pre: str, key_size: Optional[dict] = None,
                    mislead: set = frozenset()) -> collections.Counter:
    """B-cubed, joins (MUC) and exact groups over the same items in `key_of` (item -> key group) and `found_of` (item
    -> found group); a singleton has a label of its own. Recall runs over the key's groups of two or more, precision
    over the system's. `key_size` (key group -> its full size): B-cubed also by group size (recall by the key group's,
    precision by the found group's). `mislead`: B-cubed also over just these items."""
    c = collections.Counter()
    key_g, found_g = collections.defaultdict(set), collections.defaultdict(set)
    for i in key_of:
        key_g[key_of[i]].add(i)
        found_g[found_of[i]].add(i)
    for side, groups, other in (("r", key_g, found_of), ("p", found_g, key_of)):
        for lab, items in groups.items():
            if len(items) < 2:
                continue
            pieces = collections.Counter(other[i] for i in items)
            c[f"{pre}muc_{side}_num"] += len(items) - len(pieces)
            c[f"{pre}muc_{side}_den"] += len(items) - 1
            c[f"{pre}exact_{side}_n"] += 1
            if side == "r":     # rebuilt exactly: one found group, holding nothing else
                c[f"{pre}exact_hit"] += len(pieces) == 1 and len(found_g[next(iter(pieces))]) == len(items)
            band = None
            if key_size is not None:
                band = _band(key_size[lab] if side == "r" else len(items), SIZE_BANDS)
            for i in items:
                share = pieces[other[i]] / len(items)
                for tag in ("", *([f"size_{band}_"] if band else []), *(["mislead_"] if i in mislead else [])):
                    c[f"{pre}{tag}b3_{side}_sum"] += share
                    c[f"{pre}{tag}b3_{side}_n"] += 1
    return c


def _group_scores(k_grp: dict, p_grp: dict, k_rect: dict, junk: dict) -> collections.Counter:
    """Option groups (docs/GROUPING_METRICS.md). `k_grp`: key choice box -> its key group (itself when alone);
    `p_grp`: key choice box found as a choice box -> the found group (unit) of the box that found it; `junk`: found
    choice boxes that found no key choice box -> their found group."""
    c = collections.Counter()
    k_size = collections.Counter(k_grp.values())
    grouped = [a for a in k_grp if k_size[k_grp[a]] >= 2]
    # boxes proximity misleads: the nearest other key checkbox answers another question, or none
    mislead = set()
    for a in grouped:
        near = min((b for b in k_grp if b != a), key=lambda b: (_gap(k_rect[a], k_rect[b]),
                                                                 _centre_dist(k_rect[a], k_rect[b])))
        if k_grp[near] != k_grp[a]:
            mislead.add(a)
    c["grp_key_boxes"], c["grp_mislead_key"] = len(grouped), len(mislead)
    # boxes found: the joining alone
    c.update(_cluster_counts({a: k_grp[a] for a in p_grp}, p_grp, "grp_found_", key_size=k_size,
                             mislead=mislead & set(p_grp)))
    # with finding: a missed key box is left alone, a junk box belongs to no key group
    key_of = {**{("k", a): k_grp[a] for a in k_grp}, **{("p", f): ("junk", f) for f in junk}}
    found_of = {**{("k", a): p_grp.get(a, ("miss", a)) for a in k_grp}, **{("p", f): u for f, u in junk.items()}}
    c.update(_cluster_counts(key_of, found_of, "grp_all_"))
    # joins by distance, over the key's own joins (the same for every system)
    members = collections.defaultdict(list)
    for a in grouped:
        members[k_grp[a]].append(a)
    for ids in members.values():
        for a, b, g in _joins(sorted(ids), k_rect):
            band = _band(g, GAP_BANDS)
            c[f"grp_join_{band}_key"] += 1
            if a in p_grp and b in p_grp:
                c[f"grp_join_{band}_found"] += 1
                c[f"grp_join_{band}_made"] += p_grp[a] == p_grp[b]
    return c


def _unit_kinds(units_: dict, vals: dict, unit: dict, kind: dict) -> dict[str, str]:
    """A unit's type: choice for a choice box; a value is printed when all its fields are, else text."""
    parts = collections.defaultdict(set)
    for f, u in unit.items():
        if u in vals:
            parts[u].add(kind[f])
    return {u: ("printed" if parts[u] == {"printed"} else "text") if u in vals else "choice" for u in units_}


def _prf(p: float, r: float) -> str:
    f = 2 * p * r / (p + r) if p + r else 0.0
    return f"P {p:6.1%}  R {r:6.1%}  F1 {f:6.1%}"


def _pr(tp: int, found: int, key: int) -> str:
    return _prf(tp / found if found else 0.0, tp / key if key else 0.0)


def _ratio(c: collections.Counter, num: str, den: str) -> float:
    return c[num] / c[den] if c[den] else 0.0


def _b3(c: collections.Counter, pre: str) -> str:
    return _prf(_ratio(c, f"{pre}b3_p_sum", f"{pre}b3_p_n"), _ratio(c, f"{pre}b3_r_sum", f"{pre}b3_r_n"))


def _muc(c: collections.Counter, pre: str) -> str:
    return _prf(_ratio(c, f"{pre}muc_p_num", f"{pre}muc_p_den"), _ratio(c, f"{pre}muc_r_num", f"{pre}muc_r_den"))


def _exact(c: collections.Counter, pre: str) -> str:
    return _pr(c[f"{pre}exact_hit"], c[f"{pre}exact_p_n"], c[f"{pre}exact_r_n"])


def group_report(c: collections.Counter) -> list[str]:
    """Option groups (docs/GROUPING_METRICS.md): each measure over the boxes found as checkboxes, then with finding."""
    f, a = "grp_found_", "grp_all_"
    sizes = "  ".join(f"{name}: R {_ratio(c, f'{f}size_{name}_b3_r_sum', f'{f}size_{name}_b3_r_n'):.0%} "
                      f"P {_ratio(c, f'{f}size_{name}_b3_p_sum', f'{f}size_{name}_b3_p_n'):.0%}"
                      for _, name in SIZE_BANDS)
    joins = sum(c[f"grp_join_{name}_key"] for _, name in GAP_BANDS)
    gaps = "  ".join(f"{name}: {_ratio(c, f'grp_join_{name}_made', f'grp_join_{name}_found'):.0%} "
                     f"({c[f'grp_join_{name}_key'] / max(joins, 1):.0%} of joins)" for _, name in GAP_BANDS)
    return [f"  grouped, B-cubed  {_b3(c, f)}   ({c['grp_key_boxes']} boxes in key groups, "
            f"{c[f + 'b3_r_n']} of them found as checkboxes)",
            f"    with finding    {_b3(c, a)}",
            f"    joins (MUC)     {_muc(c, f)}   ({c[a + 'muc_r_den']} joins in the key)",
            f"      with finding  {_muc(c, a)}",
            f"    exact groups    {_exact(c, f)}   ({c[a + 'exact_r_n']} key groups)",
            f"      with finding  {_exact(c, a)}",
            f"    by group size   {sizes}   (B-cubed, boxes found)",
            f"    joins by gap    {gaps}   (made, of joins with both boxes found; gap in box heights)",
            f"    proximity misleads  {_b3(c, f + 'mislead_')}   ({c['grp_mislead_key']} of the boxes in key "
            f"groups, {c['grp_mislead_key'] / max(c['grp_key_boxes'], 1):.0%}: nearest checkbox in another "
            f"question; B-cubed, boxes found)"]


def text_group_report(c: collections.Counter) -> list[str]:
    """Text groups (2026-11-24): B-cubed and exact groups over the key's text boxes found as boxes."""
    sizes = "  ".join(f"{name}: R {_ratio(c, f'txt_size_{name}_b3_r_sum', f'txt_size_{name}_b3_r_n'):.0%} "
                      f"P {_ratio(c, f'txt_size_{name}_b3_p_sum', f'txt_size_{name}_b3_p_n'):.0%}" for _, name in SIZE_BANDS)
    return [f"  grouped (text)    B-cubed {_b3(c, 'txt_')}   ({c['txt_key_boxes']} boxes in {c['txt_key_groups']} key text "
            f"groups, {c['txt_b3_r_n']} of the boxes found)",
            f"    exact groups    {_exact(c, 'txt_')}",
            f"    by group size   {sizes}"]


def report(c: collections.Counter) -> list[str]:
    tp = c["group_tp"]
    return [f"  fields found      {_pr(c['found_hit'], c['found_found'], c['found_key'])}   ({c['found_key']} in the key)",
            f"    plain overlap   {_pr(c['found_hit_iou'], c['found_found'], c['found_key'])}",
            f"  boxes found       {_pr(c['box_hit'], c['box_found'], c['box_key'])}   ({c['box_key']} in the key; "
            f"groups ignored)",
            f"  typed right       {c['kind_right'] / max(c['found_hit'], 1):6.1%} of those found",
            *(f"    {t:15} {_pr(c[f'type_{t}_hit'], c[f'type_{t}_found'], c[f'type_{t}_key'])}   "
              f"({c[f'type_{t}_key']} in the key)" for t in KINDS),
            *text_group_report(c),
            *group_report(c),
            f"  grouped (pairs)   {_pr(tp, tp + c['group_fp'], tp + c['group_fn'])}   "
            f"groups rebuilt exactly {c['group_exact']} of {c['group_key']}",
            f"  splits combined   P {c['split_found_hit'] / max(c['split_found'], 1):6.1%}  "
            f"R {c['split_hit'] / max(c['split_key'], 1):6.1%}   ({c['split_key']} in the key, "
            f"{c['split_found']} combined)"]


def publisher_weights(pids, cap: int = PUBLISHER_CAP, publisher_of: Optional[dict] = None) -> dict[str, float]:
    """{page id: weight} for the publisher cap: a publisher's pages in `pids` weigh min(pages, cap) together, shared
    equally among its forms, each form's share equally among its pages. `publisher_of` {form: publisher} defaults to
    the recorded publishers; a form with none is its own publisher."""
    if publisher_of is None:
        from petey_dataset.publisher import about
        publisher_of = {f: a.get("publisher") for f, a in about().items()}
    form = lambda pid: pid.rsplit("__p", 1)[0]                                       # noqa: E731
    pages = collections.Counter(form(p) for p in pids)
    forms_of = collections.defaultdict(set)
    for f in pages:
        forms_of[publisher_of.get(f) or f].add(f)
    size = {pub: sum(pages[f] for f in fs) for pub, fs in forms_of.items()}
    out = {}
    for p in pids:
        f = form(p)
        pub = publisher_of.get(f) or f
        out[p] = min(size[pub], cap) / len(forms_of[pub]) / pages[f]
    return out


def weighted(per: dict[str, dict], weights: dict[str, float]) -> collections.Counter:
    """Per-page counts summed with each page's weight (pages without a weight count 1)."""
    tot = collections.Counter()
    for pid, c in per.items():
        w = weights.get(pid, 1.0)
        for k, v in c.items():
            tot[k] += v * w
    return tot


def capped_report(c: collections.Counter, cap: int = PUBLISHER_CAP) -> list[str]:
    """The headline lines of `report` on publisher-capped counts (`weighted` with `publisher_weights`)."""
    return [f"  publisher-capped (each publisher at most {cap} pages' worth, its forms equal):",
            f"    fields found    {_pr(c['found_hit'], c['found_found'], c['found_key'])}",
            f"    boxes found     {_pr(c['box_hit'], c['box_found'], c['box_key'])}",
            f"    typed right     {c['kind_right'] / max(c['found_hit'], 1):6.1%} of those found",
            f"    printed         {_pr(c['type_printed_hit'], c['type_printed_found'], c['type_printed_key'])}",
            f"    grouped (text)  B-cubed {_b3(c, 'txt_')}"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pred", type=Path)
    ap.add_argument("--key", type=Path, default=KEY)
    ap.add_argument("--iou", type=float, default=IOU)
    ap.add_argument("--save", type=Path, help="per-page counts as JSON")
    ap.add_argument("--cap", type=int, default=PUBLISHER_CAP, help="publisher cap in pages (0: not reported)")
    args = ap.parse_args()
    index = json.loads((args.key / "index.json").read_text())
    from petey_dataset import ignored_forms, ignored_pages
    ignored, ignored_f = ignored_pages.load(), ignored_forms.load()
    gone = lambda pid: pid in ignored or ignored_forms.page_form(pid) in ignored_f      # noqa: E731
    if dropped := [x for x in index if gone(x["page_id"])]:   # pages or whole forms ignored since the key was built
        index = [x for x in index if not gone(x["page_id"])]
        print(f"{len(dropped)} key pages ignored on the review page since the key was built: left out (rebuild the key)")
    tot, by_set, per, set_of = collections.Counter(), collections.defaultdict(collections.Counter), {}, {}
    missing = 0
    for x in index:
        key = json.loads((args.key / f"{x['page_id']}.json").read_text())
        pf = args.pred / f"{x['page_id']}.json"
        pred = json.loads(pf.read_text()) if pf.exists() else None
        missing += pred is None
        c = score_page(key, pred, args.iou)
        tot.update(c)
        set_of[x["page_id"]] = x.get("set") or x.get("side") or "all"   # the key by side has no sets (2026-11-24)
        by_set[set_of[x["page_id"]]].update(c)
        per[x["page_id"]] = dict(c)
    print(f"{len(index)} pages ({missing} with no prediction), overlap >= {args.iou}")
    print("\n".join(report(tot)))
    if args.cap:
        print("\n".join(capped_report(weighted(per, publisher_weights(per, args.cap)), args.cap)))
    for s, c in sorted(by_set.items()):
        print(f"\n{s}:")
        print("\n".join(report(c)))
        if args.cap:
            mine = {p: v for p, v in per.items() if set_of[p] == s}
            print("\n".join(capped_report(weighted(mine, publisher_weights(mine, args.cap)), args.cap)))
    if args.save:
        args.save.write_text(json.dumps(per, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
