"""A text layer for a blank's scanned pages (Andrew, 2026-11-06: "process those 5 and re-save them with text
layers"). Each page with no text is OCRed (Tesseract, through PyMuPDF) and its words are written back as invisible
text at their places, so the page looks the same and the text readers (captions, the light path) find words. Pages
that have text are left alone; widgets and everything else on a page stay. The original is copied to
runs/source_pdfs_pre_ocr/<path under source_pdfs> first.

    PYTHONPATH=. venv/bin/python scripts/add_text_layer.py <review id> [more ids]

After it: the key's page PDFs of those forms are stale (rebuild the key), and the review server keeps page images
it has drawn (restart it)."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pymupdf

import petey_dataset as D

BACKUP = D.RUNS / "source_pdfs_pre_ocr"
DPI = 300


def _tessdata() -> str | None:
    try:
        return pymupdf.get_tessdata()
    except Exception:           # noqa: BLE001 - no tessdata found: PyMuPDF's own default
        return None


def ocr_words(page: pymupdf.Page, dpi: int = DPI) -> list[tuple]:
    """(x0, y0, x1, y1, word) in page points, from an OCR of the whole page."""
    tp = page.get_textpage_ocr(dpi=dpi, full=True, language="eng", tessdata=_tessdata())
    return [w[:5] for w in page.get_text("words", textpage=tp) if w[4].strip()]


def add_layer(page: pymupdf.Page, words: list[tuple]) -> int:
    """Write each word as invisible text over its box (height from the box, width stretched to it); the count."""
    n = 0
    for x0, y0, x1, y1, word in words:
        h = y1 - y0
        if h <= 0 or x1 <= x0:
            continue
        fs = max(h * 0.9, 1.0)
        base = pymupdf.Point(x0, y1 - 0.2 * h)
        width = pymupdf.get_text_length(word, fontname="helv", fontsize=fs)
        sx = (x1 - x0) / width if width else 1.0
        page.insert_text(base, word, fontsize=fs, fontname="helv", render_mode=3,
                         morph=(base, pymupdf.Matrix(sx, 1)))
        n += 1
    return n


def process(pdf: Path, backup_root: Path = BACKUP, source_root: Path = D.SOURCE_PDFS) -> dict[int, int]:
    """OCR the pages with no text and save the file in place, the original backed up; {page (1-based): words}."""
    try:
        rel = pdf.resolve().relative_to(source_root.resolve())
    except ValueError:
        rel = Path(pdf.name)
    back = backup_root / rel
    if not back.exists():                          # a second run keeps the first original
        back.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf, back)
    done = {}
    with pymupdf.open(pdf) as doc:
        for i, page in enumerate(doc):
            if page.get_text().strip():
                continue
            done[i + 1] = add_layer(page, ocr_words(page))
        if done:
            tmp = pdf.with_suffix(".ocr_tmp.pdf")
            doc.save(str(tmp), garbage=3, deflate=True)
    if done:
        tmp.replace(pdf)
    return done


def main() -> int:
    paths = D.blueprint_paths()
    for bid in sys.argv[1:]:
        blank = D.resolve_blank(D.load(paths[bid]))
        if not blank:
            print(f"{bid}: no blank")
            continue
        got = process(blank)
        print(f"{bid}: {blank.name}: " + (", ".join(f"p{p} {n} words" for p, n in got.items()) or "every page has text"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
