"""Drawn cells on a flat key page (2026-11-20, the open-line scoring rule agreed 2026-11-16): whether the page draws a
closed box around a key field alone. A text field in such a box is scored by plain overlap (the page shows the box); one
on an underline, in open space or sharing its box with another field is marked `"open": true` and scored with its
height left out (score.py), since nothing on the page sets that height.

Read off the page picture, as the review page's click-to-add reads a clicked box (petey.validate.field_add.enclosed_box;
petey-dataset does not import petey): printed marks (gray under `INK`, or under `PALE` where thinner than `FILL`: light
gray table rules count, shaded or tinted areas do not) thickened by a pixel to close hairline gaps where two rules meet,
the white areas between them found once for the page, and a field's area the one at its centre. A
field's cell is that area when it does not reach the page's edge, holds `INSIDE` of the field and no other field's
centre."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

ZOOM = 4             # px per pt the page is read at
INK = 200            # gray level under which a pixel is a printed mark
PALE = 235           # ... and under which a thin mark is still a rule (tables ruled in light gray)
FILL = 3.0           # pt: pale marks this thick both ways are shading (a tinted field, a shaded band), not rules
PAD = 1.0            # pt the white area is grown by, out to the printed outline
INSIDE = 0.8         # share of the field's area that must lie inside its cell
NEAR_PX = 8          # px searched for white when a field's centre falls on a printed mark (a caption letter)


def white_areas(pdf: Path, page: int = 1):
    """(labels, stats) of the page's white areas: cv2 connected components (4-connected) of the unprinted pixels."""
    import cv2
    import numpy as np
    import pymupdf
    doc = pymupdf.open(str(pdf))
    try:
        pix = doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM), colorspace=pymupdf.csGRAY)
    finally:
        doc.close()
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
    pale = (img < PALE).astype(np.uint8)
    k = int(FILL * ZOOM)
    shading = cv2.morphologyEx(pale, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    ink = (img < INK).astype(np.uint8) | (pale & (1 - shading))
    ink = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    _n, labels, stats, _c = cv2.connectedComponentsWithStats(1 - ink, connectivity=4)
    return labels, stats


def _area(r) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def cell_of(labels, stats, rect: list, others: list) -> Optional[list[float]]:
    """The closed box the page draws around `rect` alone, in points; None when there is none. `others`: the centres of
    the page's other fields."""
    import numpy as np
    h, w = labels.shape
    px, py = int((rect[0] + rect[2]) / 2 * ZOOM), int((rect[1] + rect[3]) / 2 * ZOOM)
    if not (0 <= px < w and 0 <= py < h):
        return None
    if labels[py, px] == 0:                                     # on a printed mark: the nearest white pixel
        win = labels[max(py - NEAR_PX, 0):py + NEAR_PX + 1, max(px - NEAR_PX, 0):px + NEAR_PX + 1]
        ys, xs = np.nonzero(win)
        if not len(xs):
            return None
        k = np.argmin((xs - min(px, NEAR_PX)) ** 2 + (ys - min(py, NEAR_PX)) ** 2)
        px, py = max(px - NEAR_PX, 0) + int(xs[k]), max(py - NEAR_PX, 0) + int(ys[k])
    x, y, bw, bh = (int(v) for v in stats[labels[py, px], :4])
    if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:          # the white runs out to the page's edge: not enclosed
        return None
    cell = [x / ZOOM - PAD, y / ZOOM - PAD, (x + bw) / ZOOM + PAD, (y + bh) / ZOOM + PAD]
    inter = _area([max(rect[0], cell[0]), max(rect[1], cell[1]), min(rect[2], cell[2]), min(rect[3], cell[3])])
    if _area(rect) <= 0 or inter / _area(rect) < INSIDE:
        return None
    if any(cell[0] <= cx <= cell[2] and cell[1] <= cy <= cell[3] for cx, cy in others):
        return None
    return [round(v, 2) for v in cell]


def mark_open(page: dict, pdf: Path) -> int:
    """Mark each text and printed field of a page's key with no drawn cell of its own `"open": true` (clearing a stale
    mark on the others). How many are open."""
    labels, stats = white_areas(pdf)
    fields = page.get("fields") or []
    centre = {f["id"]: ((f["rect"][0] + f["rect"][2]) / 2, (f["rect"][1] + f["rect"][3]) / 2) for f in fields}
    n = 0
    for f in fields:
        f.pop("open", None)
        if f["kind"] == "choice":
            continue
        if cell_of(labels, stats, f["rect"], [c for i, c in centre.items() if i != f["id"]]) is None:
            f["open"] = True
            n += 1
    return n


def main() -> int:
    """Mark an existing key's pages in place (the open marks only; pick, fields and groups untouched)."""
    import argparse
    import json
    import petey_dataset as D
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("key", type=Path, nargs="?", default=D.KEY)
    args = ap.parse_args()
    pages = opened = text = missing = 0
    for e in json.loads((args.key / "index.json").read_text()):
        kp, pdf = args.key / f"{e['page_id']}.json", args.key / "pages" / f"{e['page_id']}.pdf"
        if not kp.exists() or not pdf.exists():
            missing += 1
            continue
        k = json.loads(kp.read_text())
        opened += mark_open(k, pdf)
        text += sum(f["kind"] != "choice" for f in k["fields"])
        kp.write_text(json.dumps(k, indent=1))
        pages += 1
    print(f"{pages} pages marked: {opened} of {text} text fields open ({opened / max(text, 1):.0%}); "
          f"{missing} pages with no key or page PDF")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
