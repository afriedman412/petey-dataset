"""CommonForms against our forms (petey_dataset.commonforms, 2026-11-06): a SafeDocs form's split and pages."""
import json

from petey_dataset import commonforms as C


def _files(tmp_path):
    pages, links = tmp_path / "pages.json", tmp_path / "links.json"
    pages.write_text(json.dumps({"splits": {"train": {"0001869": [0, 1, 2]}, "valid": {}, "test": {"7294598": [1]}}}))
    links.write_text(json.dumps({"links": {"111": "0001869", "222": "7294598", "333": "9999999"}}))
    return pages, links


def test_a_safedocs_form_gets_its_split_and_pages(tmp_path):
    pages, links = _files(tmp_path)
    assert C.for_form("bm__sd_111", pages, links) == {"split": "train", "pages": [1, 2, 3]}     # 1-based
    assert C.for_form("fl__sd_222", pages, links) == {"split": "test", "pages": [2]}


def test_other_forms_are_not_in_it(tmp_path):
    pages, links = _files(tmp_path)
    assert C.for_form("bm__sd_333", pages, links) is None        # linked to a document CommonForms does not have
    assert C.for_form("bm__sd_444", pages, links) is None        # a SafeDocs form not in CommonForms
    assert C.for_form("lib__fw9", pages, links) is None          # not from the crawl


def test_build_links_from_the_fetch_records(tmp_path):
    pages, links = _files(tmp_path)
    rec = tmp_path / "fetched.jsonl"
    rec.write_text("\n".join(json.dumps(r) for r in [{"url_id": 111, "file_name": "0001869.pdf"},
                                                     {"url_id": 555, "file_name": "1234567.pdf"}]) + "\nnot json\n")
    assert C.build_links(str(tmp_path / "fetched*.jsonl"), pages, links) == 1
    assert json.loads(links.read_text())["links"] == {"111": "0001869"}


def test_the_saved_files_are_in_place():
    assert C.for_form("bm__sd_3975687")["split"] in C.SPLITS
