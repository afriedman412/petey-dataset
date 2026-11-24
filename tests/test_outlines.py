"""The group outline class (2026-11-24): fields join the outline they sit in, choice boxes never, one field makes no
group, and the cut applies to outlines too."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runs" / "training" / "remote"))
import outlines as O   # noqa: E402

F = [{"id": "a", "rect": [10, 10, 20, 20], "kind": "text", "score": 0.9},
     {"id": "b", "rect": [22, 10, 32, 20], "kind": "text", "score": 0.8},
     {"id": "c", "rect": [34, 10, 44, 20], "kind": "choice", "score": 0.9},
     {"id": "d", "rect": [100, 100, 120, 110], "kind": "printed", "score": 0.7},
     {"id": "e", "rect": [200, 200, 210, 210], "kind": "text", "score": 0.3}]


def test_fields_join_the_outline_they_sit_in():
    out = [{"rect": [9, 9, 45, 21], "score": 0.8}, {"rect": [99, 99, 121, 111], "score": 0.9}]
    assert O.join(F, out, 0.5) == [["a", "b"]]            # c is a choice box; d alone is no group


def test_outline_cut_and_best_outline_first():
    out = [{"rect": [9, 9, 45, 21], "score": 0.4}]
    assert O.join(F, out, 0.5) == []
    two = [{"rect": [9, 9, 45, 21], "score": 0.6}, {"rect": [0, 0, 300, 300], "score": 0.9}]
    assert O.join(F, two, 0.5) == [["a", "b", "d", "e"]]   # the better-scoring outline takes them


def test_at_cut_cuts_fields_and_forms_groups():
    page = {"fields": F, "outlines": [{"rect": [9, 9, 33, 21], "score": 0.7}]}
    got = O.at_cut(page, 0.5)
    assert [f["id"] for f in got["fields"]] == ["a", "b", "c", "d"] and got["groups"] == [["a", "b"]]
    assert O.at_cut(page, 0.5, outline_cut=0.75)["groups"] == []
