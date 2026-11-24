"""split_values and the comb groups (2026-11-24): a group the comb split made is scored whatever its kind; other
groups of an uncounted kind (a name, an address in parts) stay out."""
from petey_dataset import blueprints as B


def _field(code, x, tag):
    return {"x_petey_id": code, "type": "string", "x_petey_entity": tag,
            "widget": {"page": 1, "rect": [x, 100, x + 12, 114], "widget_type": "text"}}


def _bp():
    comb = {"name": "zip", "entity_type": "postal_code", "source": "comb_split"}
    name = {"name": "who", "entity_type": "name", "source": "group_review"}
    date = {"name": "dob", "entity_type": "date", "source": "group_review"}
    return {"fields": {
        **{f"zip_{i}": _field(f"1_{i}", 50 + 13 * i, dict(comb, n=i)) for i in range(1, 6)},
        "first": _field("1_10", 200, dict(name, n=1)), "last": _field("1_11", 260, dict(name, n=2)),
        "mm": _field("1_20", 300, dict(date, n=1)), "dd": _field("1_21", 320, dict(date, n=2))}}


def test_comb_groups_count_whatever_their_kind():
    got = {(g["kind"], g["comb"]): g["fields"] for g in B.split_values(_bp())}
    assert got[("postal_code", True)] == ["1_1", "1_2", "1_3", "1_4", "1_5"]
    assert got[("date", False)] == ["1_20", "1_21"]                 # a counted kind, as before
    assert ("name", False) not in got                                # a name in parts: still out


def test_every_group_when_asked():
    assert {g["kind"] for g in B.split_values(_bp(), counted_only=False)} == {"postal_code", "name", "date"}
