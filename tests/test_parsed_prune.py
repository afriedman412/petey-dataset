"""The parsed-blueprint cache's pruning (petey_dataset/blueprints.py, 2026-11-24): copies of files that are gone are
deleted, copies of the files kept stay, a working copy's copy goes when it is saved or discarded."""
import os
import time

from petey_dataset import blueprints as B


def _bpt(folder, name):
    p = folder / name
    p.write_text("name: x\nfields: {}\n", encoding="utf-8")
    return p


def test_prune_keeps_the_kept_and_drops_the_rest(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "ROOT", tmp_path)
    cache = tmp_path / ".parsed"
    monkeypatch.setattr(B, "PARSED", cache)
    keep, gone = _bpt(tmp_path, "a.bpt"), _bpt(tmp_path, "b.bpt")
    B.load(keep)
    B.load(gone)
    assert len(list(cache.glob("*.pickle"))) == 2
    old_tmp = cache / "x.123.456.tmp"
    old_tmp.write_bytes(b"")
    os.utime(old_tmp, (time.time() - 2 * B.TMP_AGE,) * 2)
    new_tmp = cache / "y.123.456.tmp"
    new_tmp.write_bytes(b"")
    assert B.prune_parsed([keep]) == 2                    # b's copy and the old half-written file
    assert [f.name for f in cache.glob("*.pickle")] == [B._parsed_path(keep).name]
    assert new_tmp.exists() and not old_tmp.exists()      # a recent one may still be being written
    assert B.load(keep) == {"name": "x", "fields": {}}


def test_drop_parsed_forgets_one_file(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "ROOT", tmp_path)
    monkeypatch.setattr(B, "PARSED", tmp_path / ".parsed")
    p = _bpt(tmp_path, "c.bpt")
    B.load(p)
    assert B._parsed_path(p).exists()
    B.drop_parsed(p)
    assert not B._parsed_path(p).exists()
    B.drop_parsed(p)                                      # already gone: no error
