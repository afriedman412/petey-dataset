"""Bring the box's FFDNet painting home: remote/paint.py wrote <out>/ffd_ignore.json {pid: [[x0, y0, x1, y1], ...]}
(pixels of the training image). Puts those areas into the local labels (v1/labels/wild.jsonl, tag "ffd") so the spot
check and the write-up see what the box painted. The local images stay unpainted (the box's copies are the training
images).

    venv/bin/python runs/training/apply_ffd.py runs/training/v1/ffd_ignore.json
"""
import json, sys
from pathlib import Path

OUT = Path(__file__).parent / "v1"
ign = json.load(open(sys.argv[1]))
lab = OUT / "labels" / "wild.jsonl"
rows = [json.loads(l) for l in lab.open()]
n = 0
for r in rows:
    if r["pid"] in ign:
        r["ignore"] = [[b, "ffd"] for b in ign[r["pid"]]]; n += 1
with lab.open("w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(n, "pages carry ffd ignore areas,", sum(len(v) for v in ign.values()), "areas")
