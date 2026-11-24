"""The dataset build (petey_dataset.build, scripts/build_dataset.py, 2026-11-22): a build of HEAD refuses on
uncommitted inputs and names them; a page renders to the same bytes twice; folds put the test side in fold 0 and
never split a group; the empty pages kept for training depend on the page id alone; the key comparison."""
import json
import subprocess
import sys
from pathlib import Path

from petey_dataset import build as B

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_dataset as BD   # noqa: E402


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_dirty_names_uncommitted_inputs_only(tmp_path):
    _git(tmp_path, "init", "-q")
    for rel in ("blueprints/a.bpt", "runs/hand_review/a.json", "docs/notes.md"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("one")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x")
    inputs = ["blueprints", "runs/hand_review"]
    assert BD.dirty(tmp_path, inputs) == []
    (tmp_path / "docs/notes.md").write_text("two")                 # not an input
    assert BD.dirty(tmp_path, inputs) == []
    (tmp_path / "blueprints/a.bpt").write_text("two")
    (tmp_path / "runs/hand_review/b.json").write_text("new")
    got = BD.dirty(tmp_path, inputs)
    assert len(got) == 2 and any("blueprints/a.bpt" in l for l in got) and any("b.json" in l for l in got)


def test_a_page_renders_to_the_same_bytes_twice(tmp_path):
    import pymupdf
    page = tmp_path / "p1.pdf"
    doc = pymupdf.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((72, 100), "Name of applicant", fontsize=12)
    p.draw_line((72, 130), (400, 130))
    p.draw_rect(pymupdf.Rect(72, 160, 84, 172))
    doc.save(page)
    a = B.render(("x__p1", str(page), str(tmp_path / "a.jpg")))
    b = B.render(("x__p1", str(page), str(tmp_path / "b.jpg")))
    assert a[2] is None and a[1] == b[1] and a[1]["px"] == [round(a[1]["pt"][0] * 2), round(a[1]["pt"][1] * 2)]
    assert B.file_sha(tmp_path / "a.jpg") == B.file_sha(tmp_path / "b.jpg")


def test_train_negatives_by_page_id_alone():
    pids = [f"f{i}__p1" for i in range(2000)]
    kept = [p for p in pids if B.train_negative(p)]
    assert kept == [p for p in pids if B.train_negative(p)]           # the same every time
    assert 400 < len(kept) < 600                                      # about 1 in 4


def test_groups_join_split_groups_and_publishers():
    split = {"a": {"group": "g1"}, "b": {"group": "g1"}, "c": {"group": "c"}, "d": {"group": "d"}, "e": {"group": "e"}}
    about = {"c": {"publisher": "p"}, "b": {"publisher": "p"}, "e": {"publisher": None}}
    g = B.groups(split, split, about)
    assert g["a"] == g["b"] == g["c"] and len({g["a"], g["d"], g["e"]}) == 3


def test_folds_test_side_is_fold_0_and_groups_stay_whole():
    side_of = {f"f{i}": ("test" if i % 7 == 0 else "val" if i % 7 == 1 else "train") for i in range(140)}
    group_of = {f: f"g{int(f[1:]) // 3}" for f in side_of}            # groups of three
    weight = {f: 10 + int(f[1:]) % 13 for f in side_of}
    fold = B.make_folds(side_of, group_of, weight, k=7, seed=3)
    assert {f for f, k in fold.items() if k == 0} == {f for f, s in side_of.items() if s == "test"}
    assert set(fold.values()) == set(range(7))
    for g in set(group_of.values()):
        rest = {fold[f] for f in side_of if group_of[f] == g and side_of[f] != "test"}
        assert len(rest) <= 1
    assert fold == B.make_folds(side_of, group_of, weight, k=7, seed=3)
    loads = [sum(weight[f] for f, k in fold.items() if k == i) for i in range(1, 7)]
    assert max(loads) - min(loads) <= 30
    v = B.fold_valid(sorted(side_of), group_of, 3, 1)
    assert v and v == B.fold_valid(sorted(side_of), group_of, 3, 1)
    for g in set(group_of.values()):                                  # a group is all valid or none
        assert len({f in v for f in side_of if group_of[f] == g}) == 1


def test_compare_key(tmp_path):
    for d, pages in (("built", {"a__p1": 1, "b__p1": 2, "c__p1": 3}), ("committed", {"a__p1": 1, "b__p1": 9, "d__p1": 4})):
        (tmp_path / d / "train").mkdir(parents=True)
        for pid, n in pages.items():
            (tmp_path / d / "train" / f"{pid}.json").write_text(json.dumps({"n": n}))
        (tmp_path / d / "train" / "index.json").write_text("[]")
    got = B.compare_key(tmp_path / "built", tmp_path / "committed")["train"]
    assert got == {"same": 1, "differ": ["b__p1"], "only in the build": ["c__p1"], "only committed": ["d__p1"]}


def test_pins_read_from_pyproject(tmp_path):
    f = tmp_path / "pyproject.toml"
    f.write_text('dependencies = ["pyyaml", "pymupdf==1.28.2", "pillow==12.3.0", "boto3"]')
    assert B.pins(f) == {"pymupdf": "1.28.2", "pillow": "12.3.0"}


def test_to_px():
    assert B.to_px([10, 20, 30, 40], [0, 0]) == [20.0, 40.0, 60.0, 80.0]
    assert B.to_px([10, 20, 30, 40], [5, 10]) == [10.0, 20.0, 50.0, 60.0]


def test_text_groups_and_outline_class(tmp_path):
    """--classes 4 (2026-11-24): a text group's outline is one more COCO box of class 4; a choice group draws none;
    the label row's groups index the page's boxes."""
    page = {"fields": [{"id": "a", "rect": [10, 10, 20, 20], "kind": "text"}, {"id": "b", "rect": [22, 10, 32, 20], "kind": "text"},
                       {"id": "c", "rect": [50, 50, 60, 60], "kind": "choice"}, {"id": "d", "rect": [70, 50, 80, 60], "kind": "choice"},
                       {"id": "e", "rect": [10, 30, 20, 40], "kind": "printed"}],
            "groups": [["a", "b"], ["c", "d"], ["a", "zzz"]]}
    assert B.text_groups(page) == [[0, 1]]
    boxes = [[[20.0, 20.0, 40.0, 40.0], "text"], [[44.0, 20.0, 64.0, 42.0], "text"], [[100.0, 100.0, 120.0, 120.0], "choice"]]
    assert B.outline(boxes, [0, 1]) == [20.0, 20.0, 64.0, 42.0]
    images = tmp_path / "images"
    images.mkdir()
    (images / "f__p1.jpg").write_bytes(b"")
    row = {"pid": "f__p1", "form": "f", "page": 1, "side": "train", "px": [200, 200], "boxes": boxes, "groups": [[0, 1]],
           "train_negative": False}
    c3 = B.write_coco(tmp_path / "c3", [row], images, 3)
    c4 = B.write_coco(tmp_path / "c4", [row], images, 4)
    assert (c3["boxes"], c4["boxes"]) == (3, 4)
    anns = json.loads((tmp_path / "c4" / "_annotations.coco.json").read_text())
    assert [c["name"] for c in anns["categories"]] == ["text", "choice", "printed", "group"]
    g = [a for a in anns["annotations"] if a["category_id"] == 4]
    assert len(g) == 1 and g[0]["bbox"] == [20.0, 20.0, 44.0, 22.0] and g[0]["kind"] == "group"
