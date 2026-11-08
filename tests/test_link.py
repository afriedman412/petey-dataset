"""Review-page links (scripts/link.py, 2026-11-08): a form by review id or blueprint name, a page as p<n>, a field by
id or name labelled with the review page's code; wrong pages, fields and ambiguous names refused."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import link as L   # noqa: E402

LISTING = [{"id": "lib__acord125", "form": "acord125"}, {"id": "lib__i130", "form": "i130"}, {"id": "je__i130", "form": "i130"}]
DETAIL = {"path": "blueprints/acord125.bpt", "pages": [{"page": 1}, {"page": 2}],
          "fields": [{"id": "2_8", "name": "agency_name"}, {"id": "1_1", "name": "p2"}]}


def test_resolve_by_id_or_name():
    assert L.resolve("lib__acord125", LISTING) == "lib__acord125"
    assert L.resolve("acord125", LISTING) == "lib__acord125"


def test_resolve_refuses_ambiguous_and_unknown():
    with pytest.raises(ValueError, match="je__i130, lib__i130"):
        L.resolve("i130", LISTING)
    with pytest.raises(ValueError, match="not on the review page"):
        L.resolve("w9", LISTING)


def test_form_page_and_field_links():
    assert L.link("lib__acord125", "", DETAIL) == "[lib__acord125](http://localhost:5005/#review/lib__acord125)"
    assert L.link("lib__acord125", "p1", DETAIL) == "[lib__acord125 p1](http://localhost:5005/#review/lib__acord125/p1)"
    assert L.link("lib__acord125", "agency_name", DETAIL) == "[acord125_2_8](http://localhost:5005/#review/lib__acord125/2_8)"


def test_a_field_named_like_a_page_is_the_field():
    assert L.link("lib__acord125", "p2", DETAIL) == "[acord125_1_1](http://localhost:5005/#review/lib__acord125/1_1)"


def test_missing_page_or_field_refused():
    with pytest.raises(ValueError, match="no page 9"):
        L.link("lib__acord125", "p9", DETAIL)
    with pytest.raises(ValueError, match="no field nope"):
        L.link("lib__acord125", "nope", DETAIL)


def test_other_tabs_unchecked():
    assert L.link("lib__i130", "p4-G3", DETAIL, "grids") == "[lib__i130 p4-G3](http://localhost:5005/#grids/lib__i130/p4-G3)"
