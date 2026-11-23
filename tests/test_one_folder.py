"""Every blueprint in one folder, named by its review id (2026-11-22): the id is the file name, the form's name is
the id without its section tag, and a file with no tag is not a blueprint."""
from petey_dataset import blueprints as B


def test_ids_are_file_names(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "BLUEPRINTS", tmp_path)
    for name in ("lib__f1040.bpt", "bm__mu_0407a1f3c95b.bpt", "bulk__wg_00e01a392414.bpt", "untagged.bpt", "lib__x.yaml"):
        (tmp_path / name).write_text("fields: {}\n")
    paths = B.blueprint_paths()
    assert sorted(paths) == ["bm__mu_0407a1f3c95b", "bulk__wg_00e01a392414", "lib__f1040"]
    assert paths["lib__f1040"] == tmp_path / "lib__f1040.bpt" == B.blueprint_path("lib__f1040")


def test_form_name_drops_the_tag_only():
    assert B.form_name("lib__f1040") == "f1040"
    assert B.form_name("je__uscourts_b_106d_check") == "uscourts_b_106d_check"
    assert B.form_name("bm__a__b") == "a__b"


def test_every_section_tag_is_known():
    import petey_dataset as D
    tags = {bid.split("__", 1)[0] for bid in D.blueprint_paths()}
    assert tags <= set(B.SECTIONS), tags - set(B.SECTIONS)
