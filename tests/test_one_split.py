"""The one split (petey/docs/PLAN_ONE_SPLIT_2026-11-18.md; docs/DATASET_RULES.md): the side file only grows, new
forms get sides by rule (copy, publisher, balance) with no sign-off, and the key is built by side with every page of
every structure-checked form, empty pages included."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from petey_dataset import leakage as LK
from petey_dataset import split as SP
from petey_dataset.benchmark import sides as SD

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("update_key", ROOT / "scripts" / "update_key.py")
UK = importlib.util.module_from_spec(spec)
spec.loader.exec_module(UK)


# ---- the side file ----

def test_seeded_from_v2_with_the_scraped_additions_marked(tmp_path):
    v2, add = tmp_path / "split.json", tmp_path / "additions.json"
    v2.write_text(json.dumps({"made": "2026-11-06", "split": {"a": "train", "b": "test"}, "group": {"a": "g1", "b": "g2"}}))
    add.write_text(json.dumps({"b": {"side": "test", "how": "balance"}}))
    assert SP.seed_from_v2(v2, add) == {
        "a": {"side": "train", "group": "g1", "assigned": "2026-11-06", "how": "v2"},
        "b": {"side": "test", "group": "g2", "assigned": "2026-11-12", "how": "scraped 2026-11-12 (balance)"}}


def test_the_side_file_only_grows_and_a_side_never_changes(tmp_path):
    f = tmp_path / "split.json"
    SP.write({"a": {"side": "train", "group": "g", "assigned": "d", "how": "v2"}}, f)
    SP.add({"b": {"side": "val", "group": "h", "assigned": "d", "how": "balance"}}, f)
    assert SP.sides(f) == {"a": "train", "b": "val"} and SP.side("b", f) == "val" and SP.side("z", f) is None
    SP.add({"a": {"side": "train", "group": "other", "assigned": "later", "how": "x"}}, f)   # same side: kept as was
    assert SP.load(f)["a"]["how"] == "v2"
    with pytest.raises(ValueError):
        SP.add({"a": {"side": "test"}}, f)
    with pytest.raises(ValueError):
        SP.add({"c": {"side": "holdout"}}, f)
    assert SP.sides(f) == {"a": "train", "b": "val"}


def test_versions_a_resplit_freezes_the_old_version_and_marks_the_moves(tmp_path):
    f, vers = tmp_path / "split.json", tmp_path / "splits"
    SP.write({"a": {"side": "train", "group": "g", "assigned": "d", "how": "v2"},
              "b": {"side": "test", "group": "g", "assigned": "d", "how": "v2"}}, f)
    assert SP.meta(f)["version"] == 2                                    # seeded: version 2
    SP.add({"c": {"side": "val", "group": "h", "assigned": "d2", "how": "balance"}}, f)
    assert SP.meta(f)["version"] == 2                                    # growing keeps the version
    head = SP.resplit({"b": ("train", "publisher x on two sides")}, "publishers on one side", "2026-11-22", f, vers)
    assert head == {"version": 3, "made": "2026-11-22", "from": 2, "why": "publishers on one side"}
    assert SP.load(f)["b"] == {"side": "train", "group": "g", "assigned": "d", "how": "v2",
                               "moved": {"from": "test", "on": "2026-11-22", "why": "publisher x on two sides"}}
    assert SP.load(vers / "v2.json")["b"]["side"] == "test" and SP.meta(vers / "v2.json")["version"] == 2
    (vers / "v3.json").write_text("{}")                                  # a frozen version is never overwritten
    with pytest.raises(ValueError):
        SP.resplit({"a": ("val", "x")}, "again", "d", f, vers)
    assert SP.meta(f)["version"] == 3 and SP.load(f)["a"]["side"] == "train"
    with pytest.raises(ValueError):
        SP.resplit({"zz": ("val", "x")}, "no such form", "d", f, vers)


# ---- assigning new forms ----

KNOWN = {"t1": {"side": "test", "group": "gt"}, "v1": {"side": "val", "group": "gv"},
         "r1": {"side": "train", "group": "gr"}, "r2": {"side": "train", "group": "gr"}}


def test_a_copy_beats_its_publisher_and_takes_the_originals_group():
    out = SP.assign(["n1"], KNOWN, copies={"n1": ("t1", 0.9, "sscd 0.90")}, publisher_of={"n1": "v", "v1": "v"},
                    today="2026-11-22")
    assert out["n1"] == {"side": "test", "group": "gt", "how": "copy of t1 (sscd 0.90)", "assigned": "2026-11-22"}


def test_new_forms_that_copy_each_other_go_together():
    out = SP.assign(["n1", "n2"], KNOWN, copies={"n2": ("v1", 0.7, "wording 0.70")}, new_pairs=[("n1", "n2")],
                    today="d")
    assert out["n1"]["side"] == out["n2"]["side"] == "val"
    assert out["n1"]["how"] == "copies n2, a copy of v1"


def test_else_the_recorded_publishers_side_matched_exactly():
    pub = {"n1": "michigan department of treasury", "v1": "michigan department of treasury", "n2": "michigan"}
    out = SP.assign(["n1", "n2"], KNOWN, publisher_of=pub, today="d")
    assert out["n1"]["side"] == "val" and out["n1"]["how"] == "publisher michigan department of treasury"
    assert out["n1"]["group"] == "gv" and out["n2"]["how"] == "balance"


def test_else_balance_the_side_furthest_below_its_share_and_one_publisher_together():
    fields = {"r1": 60, "r2": 15, "t1": 15, "v1": 0, "n1": 5, "n2": 5, "n3": 5}
    out = SP.assign(["n1", "n2", "n3"], KNOWN, publisher_of={"n1": "a", "n2": "a", "n3": None}, fields=fields,
                    today="d")
    assert {r["how"] for r in out.values()} == {"balance"}
    assert out["n1"]["side"] == out["n2"]["side"] and out["n1"]["group"] == "publisher:a"
    assert out["n3"]["group"] == "form:n3"
    assert "val" in {r["side"] for r in out.values()}          # val holds 0 of its 15%: the first group goes there
    again = SP.assign(["n1", "n2", "n3"], KNOWN, publisher_of={"n1": "a", "n2": "a", "n3": None}, fields=fields,
                      today="d")
    assert again == out                                         # seeded


def test_forms_already_on_a_side_are_not_reassigned():
    assert SP.assign(["t1"], KNOWN, today="d") == {}


# ---- the copy check ----

def test_copies_finds_wording_and_image_copies_on_other_forms_only():
    words = ["applicant", "name", "address", "signature", "date", "county", "permit", "zoning"]
    pages = {"new__p1": {"form": "new", "vocab": words}, "new__p2": {"form": "new", "vocab": words},
             "old__p1": {"form": "old", "vocab": words}, "far__p1": {"form": "far", "vocab": ["boat", "hull", "sail"]},
             "pic__p1": {"form": "pic", "vocab": ["x1"]}}
    e = np.zeros((6, 4), np.float32); e[:, 0] = 1
    o = np.zeros((6, 4), np.float32); o[:, 1] = 1
    vec_of = {"new__p1": e, "new__p2": o, "pic__p1": e, "far__p1": o}
    hits = LK.copies(["new__p1", "new__p2"], pages, vec_of)
    got = {(h["page"], h["other_form"], h["measure"]) for h in hits}
    assert ("new__p1", "old", "wording") in got and ("new__p1", "pic", "sscd") in got
    assert not any(h["other_form"] == "new" for h in hits)        # its own pages are not copies
    assert ("new__p2", "far", "sscd") in got and not any(h["other_form"] == "far" and h["measure"] == "wording" for h in hits)


def test_find_copies_splits_known_originals_from_new_pairs():
    pages = {"a__p1": {"form": "a", "vocab": ["w"]}}
    copies, pairs, uncached = UK.find_copies({"a", "b"}, {}, pages, {})
    assert copies == {} and pairs == set() and uncached == ["b"]


# ---- the key by side ----

def test_every_page_goes_in_empty_pages_marked_ignored_pages_out():
    keys = {1: {"fields": [{"id": "f"}], "groups": []}, 3: {"fields": [{"id": "g"}], "groups": []}}
    got = SD.form_pages("t__a", keys, 4, {"t__a__p3"})
    assert [pg for pg, _ in got] == [1, 2, 4]
    assert got[1][1] == {"fields": [], "groups": []}
    assert [pg for pg, _ in SD.form_pages("t__a", keys, None, set())] == [1, 3]   # no blank: no empty pages known


def test_build_writes_sides_without_sets_and_prunes_stale_pages(tmp_path, monkeypatch):
    from petey_dataset import ignored_fields, ignored_pages
    monkeypatch.setattr(ignored_pages, "load", lambda: {"t__a__p2": {}})
    monkeypatch.setattr(ignored_fields, "load", lambda: {"t__a__p1": {"g": {}}})
    monkeypatch.setattr(SD.D, "resolve_blank", lambda bp: None)
    f = lambda i, x: {"id": i, "rect": [x, 0, x + 50, 10], "kind": "text"}  # noqa: E731
    enc = {"t__a": {"bp": {"source_pdf": "a.pdf"}, "pages": 3,
                    "keys": {1: {"fields": [f("f", 0), f("g", 100)], "groups": []}}},
           "t__b": {"bp": {}, "pages": 1, "keys": {1: {"fields": [f("h", 0)], "groups": []}}}}
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "t__gone__p1.json").write_text("{}")
    res = SD.build(enc, {"t__a": "test"}, tmp_path, pdfs=False)
    assert res["pages"] == {"train": 0, "val": 0, "test": 2}
    assert res["left out"] == {"forms with no side yet": 1, "fields ignored": 1}
    side = SD.load_side(tmp_path / "test")
    assert sorted(side) == ["t__a__p1", "t__a__p3"]
    p1, p3 = side["t__a__p1"], side["t__a__p3"]
    assert p1["side"] == "test" and "set" not in p1 and [x["id"] for x in p1["fields"]] == ["f"]
    assert p1["ignored"] == [[100, 0, 150, 10]] and "empty" not in p1
    assert p3["empty"] is True and p3["fields"] == []
    assert not (tmp_path / "test" / "t__gone__p1.json").exists()


# ---- what changed ----

def _page(form, *ids, groups=()):
    return {"form": form, "fields": [{"id": i, "rect": [n, 0, n + 1, 1], "kind": "choice"} for n, i in enumerate(ids)],
            "groups": [list(g) for g in groups]}


def test_compare_counts_forms_pages_and_changes():
    before = {"a__p1": _page("a", "x"), "a__p2": _page("a"), "b__p1": _page("b", "y")}
    after = {"a__p1": _page("a", "x", "z", groups=[("x", "z")]), "a__p2": _page("a"), "a__p3": _page("a", "q"),
             "c__p1": _page("c", "w")}
    c = UK.compare(before, after)
    assert c["forms in"] == ["c"] and c["forms out"] == ["b"]
    assert c["pages in"] == ["a__p3"] and c["pages out"] == ["b__p1"]
    assert c["pages changed"] == {"a__p1": [1, 2]}
    assert c["after"]["empty pages"] == 1 and c["after"]["option groups"] == 1 and c["after"]["fields"] == 4
