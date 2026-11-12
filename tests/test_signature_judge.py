"""The signature judge (runs/signature_judge_2026-11-11): what it reads around a box (Andrew, 2026-11-11: "box + text
on all four sides"), and that the words keep their side."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runs" / "signature_judge_2026-11-11"))


def _w(x0, y0, x1, y1, text):
    return (x0, y0, x1, y1, text, 0, 0, 0)


def test_sides_read_the_caption_below_and_the_box_past_it():
    import extract as E
    box = (100.0, 100.0, 300.0, 115.0)
    below = (100.0, 135.0, 300.0, 150.0)                 # another box under the caption: whose caption is it?
    words = [_w(100, 85, 125, 95, "Title"), _w(100, 118, 150, 128, "Signature"), _w(40, 103, 90, 113, "Applicant")]
    ctx = E._side(box, words, [box, below])
    assert ctx["A"]["text"] == "Title" and ctx["B"]["text"] == "Signature" and ctx["L"]["text"] == "Applicant"
    assert ctx["B"]["far_gap"] is not None and ctx["B"]["far_gap"] < 10
    assert ctx["A"].get("far_gap") is None


def test_words_are_tagged_with_their_side():
    import train as T
    r = {"ctx": {"I": {"text": ""}, "L": {"text": ""}, "R": {"text": "Date"}, "A": {"text": ""},
                 "B": {"text": "Signature of Applicant"}, "nl": None, "nr": "Date"}}
    toks = T.tokens(r)
    assert {"B:signature", "B:applicant", "R:date", "nr:date"} <= toks
    assert "A:signature" not in toks
