"""The key-inventory skill's script: what a rebuild would bring into a set, read off a fresh build beside the live one
(Andrew, 2026-11-17: "get an inventory of how much work is outside the key")."""
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "key-inventory" / "scripts" / "inventory.py"
spec = importlib.util.spec_from_file_location("inventory", SCRIPT)
inv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inv)


def _page(pid, n, kinds=None, groups=(), sset="municipal"):
    fields = [{"id": f"f{i}", "rect": [i * 10, 0, i * 10 + 8, 8], "kind": (kinds or {}).get(i, "text")} for i in range(n)]
    return {"page_id": pid, "set": sset, "fields": fields, "groups": [list(g) for g in groups]}


def test_new_forms_groups_by_kind_changed_pages_and_sides():
    old = {"a__f__p1": _page("a__f__p1", 3), "a__f__p2": _page("a__f__p2", 2, groups=[("f0", "f1")])}
    new = {"a__f__p1": _page("a__f__p1", 4, groups=[("f0", "f1")]),                 # a field and a split value added
           "a__f__p2": _page("a__f__p2", 2),                                        # its split value taken away
           "a__f__p3": _page("a__f__p3", 1),                                        # a new page of a form already in
           "b__g__p1": _page("b__g__p1", 5, kinds={0: "choice", 1: "choice"}, groups=[("f0", "f1"), ("f2", "f3")],
                             sset="scraped"),
           "c__h__p1": _page("c__h__p1", 2)}
    d = inv.compare(old, new, {"b__g": "test"})
    assert d["forms"] == ["b__g", "c__h"] and d["pages"] == ["a__f__p3", "b__g__p1", "c__h__p1"]
    c = d["counts"]
    assert (c["fields"], c["choice"], c["text"]) == (8, 1, 1)
    assert d["changed"] == ["a__f__p1", "a__f__p2"] and (c["+text"], c["-text"], c["fields delta"]) == (1, 1, 1)
    assert dict(d["sides"]) == {"test": 1, "no side yet": 1} and d["sets"]["scraped"] == 1 and d["dropped"] == []
    lines = inv.report("benchmark key", len(old), d)
    assert lines[0] == "benchmark key: 2 pages now, 5 after a rebuild"
    assert "new forms 2, new pages 3" in lines[1] and "1 option groups, 1 split values" in lines[1]


def test_left_out_reads_the_builds_counts():
    log = ("2930 pages from 1798 forms -> x\nleft out: {'no structure check': 85, 'not reviewed': 1718}\n"
           "picked and kept: {'picked forms ignored since': 1}\n")
    assert inv.left_out(log) == {"left out": {"no structure check": 85, "not reviewed": 1718},
                                 "picked and kept": {"picked forms ignored since": 1}}
