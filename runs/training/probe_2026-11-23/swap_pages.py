"""Position test (2026-11-23, Andrew: "swap the top and bottom of pages ... same with left and right"). Each untouched
test page image (text_ablate.py's orig) cut in two and the halves swapped, nothing scaled or flipped:

    tb   the part below the seam moved to the top, the part above it to the bottom
    lr   the part right of the seam moved to the left, the left part to the right
    same the tb seam found and the page saved again unswapped (the control: a second JPEG save, nothing moved)

The seam is a line between 30% and 70% of the page that crosses no key field (or ignored area): the one with the
least ink, ties to the middle. A page with no such line is left out of that version (counted). Writes
<out>/<tb|lr|same>/<pid>.jpg + manifest.json (the orig manifest's geometry plus "cut_px", the seam in pixels).

    python swap_pages.py --abl abl --key key/test --out swap
"""
import argparse, json
from pathlib import Path

import numpy as np
from PIL import Image

LO, HI = 0.3, 0.7


def seam(img, rects, m, axis):
    """Seam in pixels along axis (0 = a row for tb, 1 = a column for lr), or None."""
    g = np.asarray(img.convert("L")) < 160
    ink = g.sum(axis=1 - axis) if axis == 0 else g.sum(axis=0)
    n = g.shape[axis]
    s, (ox, oy) = m["scale"], m["origin"]
    blocked = np.zeros(n, bool)
    for r in rects:
        a, b = ((r[1] - oy) * s, (r[3] - oy) * s) if axis == 0 else ((r[0] - ox) * s, (r[2] - ox) * s)
        blocked[max(int(np.floor(a)), 0):min(int(np.ceil(b)) + 1, n)] = True
    cand = [i for i in range(int(n * LO), int(n * HI)) if not blocked[i]]
    if not cand:
        return None
    return min(cand, key=lambda i: (ink[i], abs(i - n / 2)))


def swap(img, c, axis):
    if axis is None:
        return img.copy()
    a = np.asarray(img)
    return Image.fromarray(np.concatenate([a[c:], a[:c]], 0) if axis == 0 else np.concatenate([a[:, c:], a[:, :c]], 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--abl", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.load((Path(a.abl) / "orig" / "manifest.json").open())
    for v, axis in (("tb", 0), ("lr", 1), ("same", None)):
        d = Path(a.out) / v
        d.mkdir(parents=True, exist_ok=True)
        out, skipped = [], 0
        for m in man:
            kf = Path(a.key) / f"{m['pid']}.json"
            if not kf.exists():
                continue
            key = json.load(kf.open())
            img = Image.open(Path(a.abl) / "orig" / f"{m['pid']}.jpg")
            c = seam(img, [f["rect"] for f in key.get("fields") or []] + list(key.get("ignored") or []), m, axis or 0)
            if c is None:
                skipped += 1
                continue
            swap(img, c, axis).save(d / f"{m['pid']}.jpg", quality=95)
            out.append({**m, "cut_px": c})
        (d / "manifest.json").write_text(json.dumps(out))
        print(v, len(out), "pages,", skipped, "with no clean seam", flush=True)
