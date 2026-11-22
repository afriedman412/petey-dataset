"""Forms marked to edit (Andrew, 2026-11-20: "maybe we need a new TO EDIT marker"), kept apart from the structure stamp."""
from petey_dataset import to_edit


def test_mark_keeps_the_first_mark_and_clear_takes_it_off(tmp_path):
    rec = tmp_path / "to_edit.json"
    assert to_edit.load(rec) == {}
    assert to_edit.mark(["a", "b", "a"], "fresh look", rec) == 2
    first = to_edit.load(rec)["a"]
    assert first["why"] == "fresh look" and first["when"]
    assert to_edit.mark(["a", "c"], "", rec) == 1                    # "a" keeps its first mark
    assert to_edit.load(rec)["a"] == first and to_edit.load(rec)["c"]["why"] == "by hand"
    assert to_edit.clear("a", rec) is True and to_edit.clear("a", rec) is False
    assert set(to_edit.load(rec)) == {"b", "c"}


def test_nothing_that_counts_validated_forms_reads_it():
    """The mark never takes a form out of the key, the training data or the counts: only the review page reads it."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "petey_dataset"
    import ast
    def imports_it(p):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.ImportFrom) and any(a.name == "to_edit" for a in n.names):
                return True
            if isinstance(n, (ast.Import, ast.ImportFrom)) and "to_edit" in ((getattr(n, "module", None) or "") + " ".join(a.name for a in n.names)):
                return True
        return False
    users = [p.relative_to(root).as_posix() for p in root.rglob("*.py") if p.name != "to_edit.py" and imports_it(p)]
    assert users == []
