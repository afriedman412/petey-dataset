"""A review sheet of the signature pass on scraped pages Andrew has not seen (2026-11-13: "might as well just make a
review page for me ... I can do that offline"). A random sample of pages from the pass (seed fixed), Jev run on just
their uncertain boxes (sample_ask.json -> jev_box.py --sample), then cards: every signature the pass calls on those
pages, and every box it calls text with a signing word near it (the likely misses). Crops from the training images
(the publisher's boxes in grey, the box in question in red). A plain HTML file: works with no connection.

    venv/bin/python runs/training/three_class/sheet.py sample [N pages]   -> sample_ask.json, sample_judge.jsonl.gz
    (then jev_box.py --sample)
    venv/bin/python runs/training/three_class/sheet.py build             -> sheet/index.html
"""
import gzip, json, random, re, sys
from pathlib import Path

HERE = Path(__file__).parent
T = HERE.parent
TEMPLATE = Path("/private/tmp/claude-501/-Users-user-Documents-code-petey-2/5d002e1e-b9f8-4a54-b159-d8ebc14383d6/"
                "scratchpad/sig50/page.html")
SIGNING = re.compile(r"\b(sign|signs|signed|signer|signature|signatures|signatory|signing)\b", re.I)
SEED = 20261113


def sample(n):
    ask = json.load(open(HERE / "ask.json"))
    pages = sorted({json.loads(l)["pid"] for l in gzip.open(HERE / "judge.jsonl.gz", "rt")})
    random.Random(SEED).shuffle(pages)
    keep = set(pages[:n])
    json.dump({p: js for p, js in ask.items() if p in keep}, open(HERE / "sample_ask.json", "w"))
    with gzip.open(HERE / "sample_judge.jsonl.gz", "wt") as f:
        for l in gzip.open(HERE / "judge.jsonl.gz", "rt"):
            if json.loads(l)["pid"] in keep:
                f.write(l)
    print(f"{len(keep)} pages sampled, {sum(len(v) for p, v in ask.items() if p in keep)} boxes for Jev")


def build():
    from PIL import Image, ImageDraw
    sig = json.load(open(HERE / "sample_signatures.json"))
    judge = {}
    for l in gzip.open(HERE / "sample_judge.jsonl.gz", "rt"):
        r = json.loads(l); judge[(r["pid"], r["j"])] = r["p"]
    pages = {p for p, _ in judge}
    rows = {}
    for l in open(T / "v2/labels/wild.jsonl"):
        r = json.loads(l)
        if r["pid"] in pages:
            rows[r["pid"]] = r
    out = HERE / "sheet"; out.mkdir(exist_ok=True)
    words = json.load(open(HERE / "sample_ask.json"))   # the boxes Jev was asked about: unsure, or a signing word near
    cards = []
    for pid in sorted(pages):
        r = rows[pid]; marked = set(sig.get(pid, []))
        near = set(words.get(pid, []))
        for j in sorted({j for p, j in judge if p == pid}):
            kind = "signature" if j in marked else ("text (was a close call)" if j in near else None)
            if kind:
                cards.append((pid, j, kind))
    img_dir = T / "v1/images/wild"
    html_cards = []
    for n, (pid, j, kind) in enumerate(cards, 1):
        r = rows[pid]
        im = Image.open(img_dir / Path(r["img"]).name).convert("RGB")
        d = ImageDraw.Draw(im)
        for i, ((x0, y0, x1, y1), _k) in enumerate(r["boxes"]):
            if i != j:
                d.rectangle([x0, y0, x1, y1], outline=(150, 150, 150), width=1)
        x0, y0, x1, y1 = r["boxes"][j][0]
        d.rectangle([x0, y0, x1, y1], outline=(220, 20, 20), width=4)
        cx0, cy0 = max(0, x0 - 340), max(0, y0 - 140)
        cx1, cy1 = min(im.width, x1 + 340), min(im.height, y1 + 110)
        im.crop((cx0, cy0, cx1, cy1)).save(out / f"{n:03d}.png")
        html_cards.append({"n": n, "bid": r["form"], "id": str(j), "code": f"{pid}_{j}", "page": r["page"],
                           "name": f"PASS SAYS: {kind.upper()}", "score": "", "kind": kind, "img": f"{n:03d}.png",
                           "link": ""})
    json.dump(html_cards, open(out / "cards.json", "w"), indent=1)
    tpl = TEMPLATE.read_text().replace("sig50-verdicts", "sigv-three-class-sheet")
    tpl = tpl.replace("<h1>Signature marks picked at random</h1>", "<h1>Scraped pages: the signature pass's calls</h1>")
    (out / "index.html").write_text(tpl.replace("__CARDS__", json.dumps(html_cards)))
    k = {}
    for c in html_cards:
        k[c["kind"]] = k.get(c["kind"], 0) + 1
    print(f"{len(html_cards)} cards: {k}")


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(int(sys.argv[2]) if len(sys.argv) > 2 else 150)
    else:
        build()
