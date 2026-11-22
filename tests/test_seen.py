"""When each form was last looked at on the review page (Andrew, 2026-11-20)."""
import pytest

from petey_dataset import seen


def test_opened_and_saved_and_the_later_of_the_two(tmp_path, monkeypatch):
    rec = tmp_path / "seen.json"
    assert seen.load(rec) == {} and seen.last("a", rec) is None
    e = seen.touch("a", "opened", rec)
    assert set(e) == {"opened"}
    seen.touch("a", "saved", rec)
    got = seen.load(rec)["a"]
    assert got["opened"] == e["opened"] and got["saved"] >= got["opened"]
    assert seen.last("a", rec) == got["saved"]
    with pytest.raises(ValueError):
        seen.touch("a", "glanced", rec)
