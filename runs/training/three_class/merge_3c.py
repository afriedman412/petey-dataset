"""Three-class detector, step 3: training set v2_3c = v2 with each box's class: text, choice, printed (hand-written:
signatures, and initials where Andrew marked them). Andrew's forms keep their kinds (printed from his signature work);
the scraped pages' checkbox / radio become choice and their text boxes the signature pass called (signatures.json,
jev_box.py) become printed. Everything else in the rows is v2's; images, key pages and the scraped images are links
into v2 (and through it v1), so the set is small.

    python3 runs/training/three_class/merge_3c.py [--signatures FILE] [--root DIR]   (DIR: runs/training, or /data)
"""
import argparse, json, os
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
CLASS = {"text": "text", "choice": "choice", "checkbox": "choice", "radio": "choice", "printed": "printed",
         "signature": "printed"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--signatures", default=str(HERE / "signatures.json"))
    ap.add_argument("--root", default=str(HERE.parent))
    a = ap.parse_args()
    root = Path(a.root); v2, out = root / "v2", root / "v2_3c"
    sig = json.load(open(a.signatures))
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    for name, target in (("images/ours", "../../v2/images/ours"), ("images/wild", "../../v1/images/wild"),
                         ("key_pages", "../v2/key_pages")):
        p = out / name
        if not p.is_symlink() and not p.exists():
            os.symlink(target, p)
    c = Counter()
    for which in ("ours", "wild"):
        with open(out / "labels" / f"{which}.jsonl", "w") as f:
            for l in open(v2 / "labels" / f"{which}.jsonl"):
                r = json.loads(l)
                marked = set(sig.get(r["pid"], [])) if which == "wild" else set()
                boxes = []
                for j, (b, k) in enumerate(r["boxes"]):
                    k = "printed" if j in marked and k == "text" else CLASS.get(k, "text")
                    boxes.append([b, k]); c[(which, k)] += 1
                r["boxes"] = boxes
                f.write(json.dumps(r) + "\n")
    print("v2_3c boxes:", dict(sorted(c.items())))
