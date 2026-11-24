"""The bulk half of the dataset build (petey_dataset.bulk, 2026-11-23): the publishers' boxes, the pages kept, the
unpainted page and the signature typing."""
import json
from pathlib import Path

import pymupdf
from PIL import Image

from petey_dataset import bulk as BK


def _form(tmp_path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.draw_line((100, 300), (400, 300), width=0.5)              # something printed where FFDNet saw a field
    for rect, ftype, name in (([100, 100, 300, 120], pymupdf.PDF_WIDGET_TYPE_TEXT, "name"),
                              ([100, 100, 300, 120], pymupdf.PDF_WIDGET_TYPE_TEXT, "name_copy"),   # stacked
                              ([100, 150, 112, 162], pymupdf.PDF_WIDGET_TYPE_CHECKBOX, "agree"),
                              ([100, 200, 400, 202], pymupdf.PDF_WIDGET_TYPE_TEXT, "rule"),        # a sliver
                              ([100, 400, 300, 420], pymupdf.PDF_WIDGET_TYPE_TEXT, "signature"),
                              ([450, 700, 520, 720], pymupdf.PDF_WIDGET_TYPE_BUTTON, "print")):
        w = pymupdf.Widget()
        w.rect, w.field_type, w.field_name = pymupdf.Rect(rect), ftype, name
        page.add_widget(w)
    p = tmp_path / "form.pdf"
    doc.save(p)
    return p


def test_widget_boxes_drop_stacked_copies_and_push_buttons(tmp_path):
    dropped = []
    boxes, _ = BK.widget_boxes(_form(tmp_path), dropped)
    assert [b["name"] for b in boxes] == ["name", "agree", "rule", "signature"]
    assert [b["kind"] for b in boxes] == ["text", "checkbox", "text", "text"]
    assert [d["widget_name"] for d in dropped] == ["name_copy"]


def test_pages_leave_out_manual_ignored_excluded_and_unlisted_forms():
    screen = {"kept": [["wild_gov", "a1", 1], ["wild_gov", "b2", 1], ["wild_private", "c3", 2], ["wild_gov", "d4", 1],
                       ["wild_gov", "e5", 3]],
              "negatives": [["wild_gov", "a1", 2]]}
    forms = {"wild_gov": {u: {"file": f"city/{u}.pdf", "sector": "city", "site": "x.gov"} for u in ("a1", "b2", "d4")},
             "wild_private": {"c3": {"file": "biz/c3.pdf", "sector": "biz", "site": "x.com"}}}
    out, left = BK.pages(manual={"bulk__wg_b2"}, ignored={"safe__wp_c3"}, excluded={"wild__wg_d4"},
                         screen=screen, forms=forms)
    assert [(p["form"], p["page"], p["negative"]) for p in out] == [("wild__wg_a1", 1, False), ("wild__wg_a1", 2, True)]
    assert left == {"manual (structure-checked)": 1, "ignored form": 1, "publisher on val or test": 1,
                    "no PDF in the checksum list": 1}


def test_a_page_is_rendered_unpainted_and_signatures_are_typed(tmp_path):
    # Andrew, 2026-11-23: no painting; an unboxed printed field stays on the page as the PDF shows it
    pdf = _form(tmp_path)
    pid = "wild__wg_a1__p1"
    sigs = {pid: [[100.0, 400.0, 300.0, 420.0]]}
    images = tmp_path / "images"
    images.mkdir()
    rows, err = BK.build_form(("wild__wg_a1", str(pdf), [(1, False)], sigs, str(images), 2.0, 85,
                               {"area": "wild_gov", "site": "x.gov", "sector": "city"}))
    assert err is None and len(rows) == 1
    r = rows[0]
    kinds = sorted(k for _, k in r["boxes"])
    assert kinds == ["checkbox", "printed", "text"]                 # the sliver out, the signature box typed printed
    assert "ignore" not in r
    im = Image.open(images / f"{pid}.jpg").convert("L")
    assert min(im.getpixel((x, y)) for x in range(495, 506) for y in range(597, 604)) < 200   # the unboxed line is kept
    assert r["px"] == [1224, 1584] and r["train_negative"] is False and r["side"] == "train"
    json.dumps(r)


def test_recorded_signatures_with_no_publisher_box_are_added_as_printed(tmp_path):
    # 2026-11-23 signature pass: signature lines publishers drew no box for become printed fields; one recorded on a
    # spot a publisher box already holds is that box, not a second field
    pdf = _form(tmp_path)
    pid = "wild__wg_a1__p1"
    adds = {pid: [[100.0, 500.0, 300.0, 520.0],          # open space: added
                  [100.5, 100.0, 300.0, 120.0]]}         # on the publisher's "name" box: not added
    images = tmp_path / "images"
    images.mkdir()
    rows, err = BK.build_form(("wild__wg_a1", str(pdf), [(1, False)], {}, str(images), 2.0, 85, {}, adds))
    assert err is None
    boxes = rows[0]["boxes"]
    assert [b for b in boxes if b[1] == "printed"] == [[[200.0, 1000.0, 600.0, 1040.0], "printed"]]
    assert sorted(k for _, k in boxes) == ["checkbox", "printed", "text", "text"]
