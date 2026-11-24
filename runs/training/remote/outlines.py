"""A found box joins the group outline it sits in: the fourth class of the 2026-11-24 detector
(petey/docs/PLAN_GROUPING_2026-11-24.md step 5; petey_dataset.build with --classes 4 draws each text group's outline
as a box of its own). predict.py writes a page's outlines beside its fields (`outlines`: [{rect, score}]); the groups
are formed here at scoring time, at a cut, so the cut can be picked on the val side like the fields' cut.

No imports beyond the standard library: the box's scoring and the home scorer both read it.
"""
from __future__ import annotations

SHARE = 0.8        # a field is inside an outline when this much of its area is


def _area(r) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _inter(a, b) -> float:
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def join(fields: list[dict], outlines: list[dict], cut: float, share: float = SHARE) -> list[list]:
    """The groups: each text or printed field joins the best-scoring outline (score >= `cut`) holding `share` of its
    area; an outline with two or more fields is a group. Choice boxes never join (grouping is text groups only)."""
    keep = sorted((o for o in outlines if o.get("score", 1.0) >= cut), key=lambda o: -o.get("score", 1.0))
    if not keep:
        return []
    members: dict[int, list] = {}
    for f in fields:
        if f.get("kind") == "choice":
            continue
        a = _area(f["rect"])
        if a <= 0:
            continue
        for k, o in enumerate(keep):
            if _inter(f["rect"], o["rect"]) >= share * a:
                members.setdefault(k, []).append(f["id"])
                break
    return [ids for _, ids in sorted(members.items()) if len(ids) >= 2]


def at_cut(page: dict, cut: float, outline_cut: float | None = None) -> dict:
    """A prediction page (fields with scores, outlines with scores) cut at `cut`, its groups from the outlines at
    `outline_cut` (default: the same cut)."""
    fields = [f for f in page.get("fields") or [] if f.get("score", 1.0) >= cut]
    groups = join(fields, page.get("outlines") or [], cut if outline_cut is None else outline_cut)
    return {"fields": fields, "groups": groups}
