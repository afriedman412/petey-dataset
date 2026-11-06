"""A text layer for scanned pages (scripts/add_text_layer.py, 2026-11-06): an image-only page gets its words back as
invisible text; a page with text and the original file are left as they were."""
import shutil
import sys
from pathlib import Path

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import add_text_layer as A   # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("tesseract"), reason="needs Tesseract")


def _scan(path: Path) -> None:
    """Page 1 real text; page 2 the same words, but only as a picture of them."""
    src = pymupdf.open()
    p = src.new_page(width=612, height=792)
    p.insert_text((72, 100), "APPLICATION FOR PERMIT", fontsize=24)
    pix = p.get_pixmap(dpi=200)
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).insert_text((72, 100), "Name of applicant", fontsize=12)
    doc.new_page(width=612, height=792).insert_image(pymupdf.Rect(0, 0, 612, 792), pixmap=pix)
    doc.save(str(path))


def test_an_image_page_gets_its_words(tmp_path):
    src = tmp_path / "source_pdfs" / "x" / "form.pdf"
    src.parent.mkdir(parents=True)
    _scan(src)
    before = src.read_bytes()
    got = A.process(src, tmp_path / "backup", tmp_path / "source_pdfs")
    assert list(got) == [2] and got[2] >= 3
    with pymupdf.open(src) as doc:
        assert "Name of applicant" in doc[0].get_text()
        words = doc[1].get_text("words")
        assert "PERMIT" in doc[1].get_text().upper()
        permit = next(w for w in words if "PERMIT" in w[4].upper())
        assert 72 < permit[0] < 450 and 70 < permit[1] < 110          # where the word is drawn
    assert (tmp_path / "backup" / "x" / "form.pdf").read_bytes() == before
    assert A.process(src, tmp_path / "backup", tmp_path / "source_pdfs") == {}     # every page has text now
