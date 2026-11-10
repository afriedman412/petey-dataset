"""Paint FFDNet-L's uncovered boxes white on the scraped training images and record them as ignore areas (tag "ffd")
in the labels. A box is uncovered when no publisher box overlaps it (share of the smaller box >= COVER) or shares its
line; boxes under --cut are not used. Rewrites <data>/labels/<set>.jsonl in place and writes <out>/ffd_ignore.json
{pid: [[x0, y0, x1, y1], ...]} to carry home. A rerun with a lower cut repaints (white over white is harmless) and
replaces each page's ffd list with the fuller one.

    python paint.py --data /data/v1 --out /data/out [--set wild] [--cut 0.3]
"""
import argparse, json, collections
from pathlib import Path
from PIL import Image, ImageDraw

COVER = 0.3
PAD = 2


def overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    m = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / m if m > 0 else 0


def same_line(a, b):
    return abs((a[1] + a[3]) / 2 - (b[1] + b[3]) / 2) <= 12 and min(a[2], b[2]) - max(a[0], b[0]) > 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="wild"); ap.add_argument("--cut", type=float, default=0.3)
    a = ap.parse_args()
    ffd = {}
    for l in (Path(a.out) / "ffd_boxes.jsonl").open():
        r = json.loads(l); ffd[r["pid"]] = [b for b in r["boxes"] if b[4] >= a.cut]
    lab = Path(a.data) / "labels" / f"{a.set}.jsonl"
    rows = [json.loads(l) for l in lab.open()]
    c = collections.Counter(); carry = {}
    for r in rows:
        if r["pid"] not in ffd:
            c["skipped"] += 1; continue
        r["ignore"] = [x for x in r["ignore"] if x[1] != "ffd"]
        pub = [b for b, _ in r["boxes"]]
        unc = [b[:4] for b in ffd[r["pid"]] if not any(overlap(b, h) >= COVER or same_line(b, h) for h in pub)]
        c["ffd boxes"] += len(ffd[r["pid"]]); c["uncovered"] += len(unc); c["pages"] += 1
        if not unc:
            continue
        c["pages painted"] += 1
        img = Path(a.data) / r["img"]
        im = Image.open(img).convert("RGB"); d = ImageDraw.Draw(im)
        for x0, y0, x1, y1 in unc:
            d.rectangle([x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD], fill=(255, 255, 255))
        im.save(img, quality=85)
        r["ignore"] = [[[x0, y0, x1, y1], "ffd"] for x0, y0, x1, y1 in unc]
        carry[r["pid"]] = [[x0, y0, x1, y1] for x0, y0, x1, y1 in unc]
    with lab.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(carry, (Path(a.out) / "ffd_ignore.json").open("w"))
    print(dict(c))
