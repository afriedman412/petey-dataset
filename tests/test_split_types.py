"""The split-value taxonomy (petey_dataset/split_types.py): the comb kinds added 2026-11-24, and what counts."""
from petey_dataset import split_types as T


def test_comb_kinds_are_kinds():
    for k in ("money", "postal_code", "state", "unit", "quantity", "text", "date", "phone", "id_number", "time"):
        assert k in T.names()


def test_counted_kinds_unchanged():
    assert set(T.counted()) == {"date", "phone", "id_number"}
    assert not T.counts("postal_code") and not T.counts(None)


def test_parts_leave_out_other():
    assert "other" not in T.parts() and T.parts()["postal_code"] == ()
