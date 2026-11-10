"""Step 4 of docs/PLAN_TRAINING_RUN_2026-11-09.md: pages drawn for Andrew to look at before anything trains. Labels
in green, ignore areas in red (sig / band / ignored written on them). Writes runs/training/v1/spot_check/<pid>.png and
index.html. Half the pages from each set, a plain random sample (the first version preferred pages with painted areas,
which made the worst pages look typical: Andrew, 2026-11-09). Each heading
links the page: ours to the review page (docs/LINKS.md), scraped pages (not in the review app) to the PDF on disk and
the page it was scraped from.

    venv/bin/python runs/training/spot_check.py [--n 30] [--seed 11]
"""
import argparse, json, random
from pathlib import Path
from PIL import Image, ImageDraw

OUT = Path(__file__).parent / "v1"
ACQ = OUT.parents[1] / "acquisition"
REVIEW = "http://localhost:5005/#review"


def sources():
    """url_id -> (pdf path, url, found_on) for the scraped forms."""
    out = {}
    for src in ("wild_gov", "wild_private"):
        for l in (ACQ / src / "fetched.jsonl").open():
            r = json.loads(l)
            if r.get("kept"):
                out[r["url_id"]] = (ACQ / src / "pdf" / r["sector"] / r["file_name"], r.get("url"), r.get("found_on"))
    return out


def links(r, src):
    if r["set"] == "ours":
        return f"<a href='{REVIEW}/{r['form']}/p{r['page']}'>{r['form']} p{r['page']}</a> (review page)"
    pdf, url, found = src.get(r["form"].split("__", 1)[1][3:], (None, None, None))
    out = [f"{r['form']} p{r['page']}"]
    if pdf:
        out.append(f"<a href='file://{pdf}'>PDF on disk</a>")
    if url:
        out.append(f"<a href='{url}'>source PDF</a>")
    if found:
        out.append(f"<a href='{found}'>page it was scraped from</a>")
    return " &middot; ".join(out)
COL = {"boxes": (0, 160, 0), "ffd": (220, 0, 0), "uncovered": (220, 0, 0), "sig": (220, 0, 0)}


def draw(row, dst):
    im = Image.open(OUT / row["img"]).convert("RGB")
    d = ImageDraw.Draw(im)
    for r, why in row["ignore"]:
        d.rectangle(r, outline=COL.get(why, COL["sig"]), width=3)
        d.text((r[0] + 3, r[1] + 2), why, fill=COL.get(why, COL["sig"]))
    for r, kind in row["boxes"]:
        d.rectangle(r, outline=COL["boxes"], width=2)
    im.save(dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=30); ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    picked = []
    for which in ("wild", "ours"):
        lab = OUT / "labels" / f"{which}.jsonl"
        if not lab.exists():
            continue
        rows = [json.loads(l) for l in lab.open()]
        rows = [r for r in rows if not r["negative"]]
        picked += rng.sample(rows, min(len(rows), a.n // 2))
    sc = OUT / "spot_check"; sc.mkdir(exist_ok=True)
    for f in sc.glob("*"):
        f.unlink()
    src = sources()
    html = ["<html><body style='font-family:sans-serif'><h2>Training data spot check: labels green; red = painted white in the training image (a field FFDNet-L sees with no publisher box under it, scraped pages only)</h2>"]
    for r in picked:
        png = sc / f"{r['pid']}.png"
        draw(r, png)
        html.append(f"<h3>{links(r, src)} &mdash; {r['set']} set, {r['side']} side, boxes {len(r['boxes'])}, ignore areas {len(r['ignore'])}</h3>"
                    f"<img src='{png.name}' style='max-width:100%;border:1px solid #888'>")
    (sc / "index.html").write_text("\n".join(html) + "</body></html>")
    print(len(picked), "pages drawn to", sc)
