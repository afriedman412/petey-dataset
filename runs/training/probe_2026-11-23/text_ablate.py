"""Text ablation (2026-11-23, Andrew: how much does printed text drive the detector's decisions; the font swap is a
leakage question). Each flat key page PDF (build key/<side>/pages/<pid>.pdf) is rendered as the build renders it
(SCALE 2.0, JPEG 85) in five versions, everything but the words left as it is:

    orig      untouched
    helv      every word redrawn in Helvetica: same text, size, place, colour, width
    cour      the same in Courier (a very different face)
    scramble  as helv, but each letter a random letter (case kept), each digit a random digit; spaces and punctuation kept
    blank     no words

How: every text object on the page is switched to invisible (text render mode 3, in the page's content streams and
its form XObjects), so nothing on the page moves; the words are then drawn on top (stretched to the original width).
Fill runs typed as characters (underscores, and dot / dash leaders of 3 or more) are lines, not words, and symbol
characters (checkboxes typed as text: box shapes, dingbats, symbol-font and private-use glyphs, bullets) are marks,
not words: in every version their pixels are copied back from the original render, so all versions share the same
fill-in lines and checkboxes, and only letters, digits and punctuation change. Text
drawn as outlines or inside images is not text to the PDF and stays in every version.

    python text_ablate.py --pages <build>/key/test/pages --out <dir> [--limit N] [--versions orig helv ...]
"""
import argparse, io, json, random, re, string, time
from pathlib import Path

import pymupdf
from PIL import Image

SCALE, JPEG_Q = 2.0, 85
VERSIONS = ["orig", "helv", "cour", "scramble", "blank"]
FONT = {"helv": "helv", "cour": "cour", "scramble": "helv"}
BOLD = {"helv": "hebo", "cour": "cobo"}                   # bold spans stay bold: only the face changes
ASCII = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
                       "\u2022": "*", "\u00a0": " ", "\u2026": "..."})
LEADER = set("_.-\u2026\u00b7")


SYMBOL_FONT = ("wingding", "dingbat", "webding", "symbol", "gothic", "segoeuisymbol", "marlett")
WORD_PUNCT = set(".,;:!?'\"()[]{}/\\&%$#@*+=<>-_|~^`\u2018\u2019\u201c\u201d\u2013\u2014\u00a7\u00b0")


def is_fill(run):
    return set(run) <= LEADER and ("_" in run or len(run) >= 3)


def kind_of(ch, font):
    """'fill' (leader characters), 'word' (letters, digits, punctuation, spaces) or 'mark' (any other symbol)."""
    if ch in LEADER:
        return "fill"
    if any(k in font.lower().replace("-", "") for k in SYMBOL_FONT) and not ch.isspace():
        return "mark"
    if ch.isalnum() or ch.isspace() or ch in WORD_PUNCT:
        return "word"
    return "mark"


def pieces(page):
    """(words, fills): words = [{text, size, origin, x0, x1, color}] (horizontal text only), fills = [rect in points],
    and the number of rotated spans (made invisible, not redrawn)."""
    words, fills, rotated = [], [], 0
    for b in page.get_text("rawdict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)["blocks"]:
        for line in b.get("lines", []):
            horizontal = abs(line["dir"][0] - 1) < 1e-3 and abs(line["dir"][1]) < 1e-3
            for s in line["spans"]:
                chars = [c for c in s["chars"]]
                if not chars:
                    continue
                if not horizontal:
                    rotated += any(c["c"].strip() for c in chars)
                    continue
                # split the span into runs of fill characters, symbol marks and words
                k = [kind_of(c["c"], s["font"]) for c in chars]
                runs, cur = [], [0]
                for i in range(1, len(chars)):
                    if k[i] == k[cur[-1]]:
                        cur.append(i)
                    else:
                        runs.append(cur); cur = [i]
                runs.append(cur)
                for idx in runs:
                    r = [chars[i] for i in idx]
                    t = "".join(c["c"] for c in r)
                    y = r[0]["origin"][1]
                    if k[idx[0]] == "mark":
                        fills.append([min(c["bbox"][0] for c in r) - 0.5, min(c["bbox"][1] for c in r) - 0.5,
                                      max(c["bbox"][2] for c in r) + 0.5, max(c["bbox"][3] for c in r) + 0.5])
                    elif is_fill(t):
                        fills.append([r[0]["bbox"][0], y - 0.3 * s["size"], r[-1]["bbox"][2], y + 0.3 * s["size"]])
                    elif t.strip():
                        words.append({"text": t, "size": s["size"], "origin": r[0]["origin"], "x0": r[0]["bbox"][0],
                                      "x1": r[-1]["bbox"][2], "color": s["color"], "bold": bool(s["flags"] & 16)})
    return words, fills, rotated


def scramble(t, rng):
    return "".join(rng.choice(string.ascii_uppercase) if c.isupper() else rng.choice(string.ascii_lowercase)
                   if c.islower() else rng.choice(string.digits) if c.isdigit() else
                   rng.choice(string.ascii_lowercase) if c.isalpha() else c for c in t)


BT = re.compile(rb"(?<![A-Za-z])BT(?![A-Za-z])")
TR = re.compile(rb"(?<![A-Za-z0-9.])[0-7]\s+Tr(?![A-Za-z])")


def hide_text(doc, page):
    """Every text object on the page invisible (render mode 3): page content streams and form XObjects."""
    xrefs = set(page.get_contents())
    for x in page.get_xobjects():
        xrefs.add(x[0])
    seen = set()
    while xrefs:
        x = xrefs.pop()
        if x in seen:
            continue
        seen.add(x)
        try:
            raw = doc.xref_stream(x)
        except Exception:  # noqa
            continue
        if raw is None:
            continue
        new = TR.sub(b"3 Tr", BT.sub(b"BT 3 Tr", raw))
        if new != raw:
            doc.update_stream(x, new)
        # nested form XObjects
        res = doc.xref_get_key(x, "Resources/XObject")
        if res[0] == "dict":
            xrefs.update(int(v) for v in re.findall(r"(\d+) 0 R", res[1]))


def to_img(page):
    pix = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), colorspace=pymupdf.csRGB, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def version_image(src, version, rng):
    """(PIL image of the page in that version, geometry, stats)."""
    doc = pymupdf.open(src)
    page = doc[0]
    geo = {"pt": [round(page.rect.width, 2), round(page.rect.height, 2)],
           "origin": [round(page.rect.x0, 2), round(page.rect.y0, 2)]}
    orig = to_img(page)
    if version == "orig":
        doc.close()
        return orig, geo, {}
    words, fills, rotated = pieces(page)
    hide_text(doc, page)
    if version != "blank":
        for w in words:
            font = BOLD[FONT[version]] if w["bold"] else FONT[version]
            text = w["text"].translate(ASCII)
            text = scramble(text, rng) if version == "scramble" else text
            w_new = pymupdf.get_text_length(text, fontname=font, fontsize=w["size"])
            if w_new <= 0 or w["size"] <= 0:
                continue
            p, c = pymupdf.Point(w["origin"]), w["color"]
            page.insert_text(p, text, fontname=font, fontsize=w["size"],
                             color=(((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255),
                             morph=(p, pymupdf.Matrix((w["x1"] - w["x0"]) / w_new, 1)))
    img = to_img(page)
    doc.close()
    ox, oy = geo["origin"]
    for f in fills:                                   # the fill-in lines, pixel for pixel from the original
        box = tuple(int(round(v)) for v in ((f[0] - ox) * SCALE, (f[1] - oy) * SCALE, (f[2] - ox) * SCALE, (f[3] - oy) * SCALE))
        img.paste(orig.crop(box), box[:2])
    return img, geo, {"words": len(words), "fills": len(fills), "rotated": rotated}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only", nargs="*", help="these page ids only")
    ap.add_argument("--versions", nargs="*", default=VERSIONS)
    a = ap.parse_args()
    pymupdf.TOOLS.mupdf_display_errors(False)
    pdfs = sorted(Path(a.pages).glob("*.pdf"))
    if a.only:
        pdfs = [p for p in pdfs if p.stem in set(a.only)]
    pdfs = pdfs[:a.limit] if a.limit else pdfs
    t0, stats = time.time(), {}
    for v in a.versions:
        d = Path(a.out) / v
        d.mkdir(parents=True, exist_ok=True)
        man, tot, errs = [], {}, {}
        for pdf in pdfs:
            rng = random.Random(pdf.stem)                   # the same scramble every run
            try:
                img, geo, st = version_image(pdf, v, rng)
                buf = io.BytesIO(); img.save(buf, "JPEG", quality=JPEG_Q)
                if v == "orig":                             # byte-identical to the build's render
                    doc = pymupdf.open(pdf)
                    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), colorspace=pymupdf.csRGB, alpha=False)
                    (d / f"{pdf.stem}.jpg").write_bytes(pix.tobytes("jpeg", jpg_quality=JPEG_Q)); doc.close()
                else:
                    (d / f"{pdf.stem}.jpg").write_bytes(buf.getvalue())
                man.append({"pid": pdf.stem, "side": "test", **geo, "px": list(img.size), "scale": SCALE})
                for k, x in st.items():
                    tot[k] = tot.get(k, 0) + x
            except Exception as e:  # noqa
                errs[pdf.stem] = f"{type(e).__name__}: {e}"
        (d / "manifest.json").write_text(json.dumps(man))
        stats[v] = {"pages": len(man), **tot, "errors": errs}
        print(v, json.dumps({k: (len(x) if k == "errors" else x) for k, x in stats[v].items()}),
              f"{time.time() - t0:.0f}s", flush=True)
    (Path(a.out) / "ablate_stats.json").write_text(json.dumps(stats, indent=1))
