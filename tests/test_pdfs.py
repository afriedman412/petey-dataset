"""The PDFs' checksum lists (petey_dataset.pdfs, 2026-11-22): a blueprint's blank resolves to one listed file or
fails, a file with other bytes is caught, a fetch keeps only the listed bytes, and a list holds only files whose
bucket copy is the local one."""
import hashlib
import json

import pytest

from petey_dataset import pdfs as P


def _entry(data: bytes, version="v1"):
    return [hashlib.sha256(data).hexdigest(), len(data), version]


def test_resolve_by_path_then_by_unique_name():
    files = {"irs/f1040.pdf": [], "acord/acord_25.pdf": [], "a/form.pdf": [], "b/form.pdf": []}
    assert P.resolve("irs/f1040.pdf", files) == "irs/f1040.pdf"
    assert P.resolve("acord_25.pdf", files) == "acord/acord_25.pdf"
    with pytest.raises(KeyError, match="2 files"):
        P.resolve("form.pdf", files)                 # two of that name: never picked by folder order
    with pytest.raises(KeyError, match="no file"):
        P.resolve("gone.pdf", files)


def test_check_catches_other_bytes(tmp_path):
    f = tmp_path / "x.pdf"
    f.write_bytes(b"%PDF-1.7 one")
    P.check(f, _entry(b"%PDF-1.7 one"))
    with pytest.raises(P.Mismatch):
        P.check(f, _entry(b"%PDF-1.7 two"))
    with pytest.raises(P.Mismatch):
        P.check(tmp_path / "missing.pdf", _entry(b"x"))


class FakeS3:
    def __init__(self, objects):
        self.objects, self.calls = objects, []

    def download_file(self, bucket, key, dest, ExtraArgs=None):
        self.calls.append((key, (ExtraArgs or {}).get("VersionId")))
        with open(dest, "wb") as f:
            f.write(self.objects[key])


def test_fetch_gets_the_listed_version_and_checks_it(tmp_path):
    data = b"%PDF-1.7 blank"
    s3 = FakeS3({"source_pdfs/irs/f1040.pdf": data})
    got = P.fetch("source_pdfs", "irs/f1040.pdf", _entry(data, "abc"), tmp_path / "f1040.pdf", client=s3)
    assert got.read_bytes() == data and s3.calls == [("source_pdfs/irs/f1040.pdf", "abc")]
    P.fetch("source_pdfs", "irs/f1040.pdf", _entry(data, "abc"), got, client=s3)
    assert len(s3.calls) == 1                         # already there with the right bytes: not fetched again
    s3.objects["source_pdfs/irs/f1040.pdf"] = b"%PDF-1.7 overwritten"
    with pytest.raises(P.Mismatch):
        P.fetch("source_pdfs", "irs/f1040.pdf", _entry(data, "abc"), tmp_path / "again.pdf", client=s3)
    assert not (tmp_path / "again.pdf").exists() and not (tmp_path / "again.pdf.part").exists()


def test_make_lists_only_files_the_bucket_holds(tmp_path):
    root = tmp_path / "source_pdfs"
    for rel, data in {"irs/a.pdf": b"aaa", "irs/b.pdf": b"bbb", "irs/c.pdf": b"ccc", "_inbox/d.pdf": b"d",
                      "irs/.DS_Store": b""}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    md5 = lambda b: hashlib.md5(b).hexdigest()          # noqa: E731
    objects = {"source_pdfs/irs/a.pdf": {"version": "va", "etag": md5(b"aaa"), "size": 3},
               "source_pdfs/irs/b.pdf": {"version": "vb", "etag": md5(b"old"), "size": 3},     # an older copy
               "source_pdfs/irs/z.pdf": {"version": "vz", "etag": md5(b"zz"), "size": 2}}
    man, problems = P.make("source_pdfs", root, "source_pdfs", objects)
    assert man["files"] == {"irs/a.pdf": [hashlib.sha256(b"aaa").hexdigest(), 3, "va"]}
    assert problems == {"not in the bucket": ["irs/c.pdf"], "bucket copy differs": ["irs/b.pdf"]}
    assert man["only in the bucket"] == 1


def test_bulk_forms_keep_the_kept_rows_with_their_files(tmp_path):
    rows = [{"url_id": "u1", "kept": True, "sector": "county", "file_name": "u1.pdf", "domain": "x.gov"},
            {"url_id": "u2", "kept": False, "sector": "county", "file_name": "u2.pdf", "domain": "x.gov"},
            {"url_id": "u3", "kept": True, "sector": "city", "file_name": "u3.pdf", "host": "y.org"}]
    forms = P.bulk_forms(json.dumps(r) for r in rows)
    assert forms == {"u1": {"file": "county/u1.pdf", "site": "x.gov", "sector": "county"},
                     "u3": {"file": "city/u3.pdf", "site": "y.org", "sector": "city"}}
    root = tmp_path / "pdf"
    (root / "county").mkdir(parents=True)
    (root / "county" / "u1.pdf").write_bytes(b"u1")
    objects = {"bulk_pdfs/wild_gov/county/u1.pdf": {"version": "v", "etag": hashlib.md5(b"u1").hexdigest(), "size": 2}}
    man, _ = P.make("wild_gov", root, "bulk_pdfs/wild_gov", objects, forms)
    assert list(man["forms"]) == ["u1"]               # a form whose file is not listed is left out
