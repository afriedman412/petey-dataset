"""A form's publisher (petey/docs/PLAN_PUBLISHERS_2026-11-22.md): the host from the download address, the author and
title from the form's first page (the model call faked here), and the choice between them."""
import json
from types import SimpleNamespace

from petey_dataset import publisher as P

import pytest


@pytest.fixture
def blank(tmp_path):
    """A one-page blank with a text layer."""
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Form 8825  Rental Real Estate Income")
    page.insert_text((72, 760), "Department of the Treasury Internal Revenue Service")
    doc.new_page().insert_text((72, 760), "Form 8825 (Rev. 11-2018) page 2 footer")
    p = tmp_path / "f8825.pdf"
    doc.save(str(p))
    return p


# ---- the host ----

def test_registrable_domain_from_the_bundled_suffix_list():
    assert P.registrable("forms.revenue.gov.uk") == "revenue.gov.uk"
    assert P.registrable("www.beavertontownshipmi.gov") == "beavertontownshipmi.gov"
    assert P.registrable("co.douglas.or.us") == "douglas.or.us"
    assert P.registrable("lifegatechurch.s3.amazonaws.com") == "amazonaws.com"


def test_own_site():
    assert P.host_publisher("https://www.dgcoks.gov/DocumentCenter/View/1/x.pdf") == ("dgcoks.gov", "own site")
    assert P.host_publisher(None) == (None, "no address")


def test_revize_town_from_either_address_shape():
    assert P.host_publisher("https://cms8.revize.com/revize/sheltonwa/municipal%20court/forms/a.pdf")[0] == "revize/sheltonwa"
    # the town first in the path; before 2026-11-22 this read "Document_center"
    assert P.host_publisher("https://cms7files.revize.com/bradburyca/Document_center/Services/a.pdf")[0] == "revize/bradburyca"
    # a file at the top of the path names no town: the found-on page does
    assert P.host_publisher("https://cms2.revize.com/revize/a.pdf", "https://www.tbid.gov/x") == ("tbid.gov", "found-on page")


def test_customer_in_a_shared_host_name():
    assert P.host_publisher("https://lifegatechurch.s3.amazonaws.com/documents/a.pdf") == \
        ("amazonaws.com/lifegatechurch", "customer in address")
    assert P.host_publisher("https://ca-hemet.civicplus.com/DocumentCenter/View/3418/a")[0] == "civicplus.com/ca-hemet"


def test_machine_made_names_fall_back_to_the_found_on_page_then_unknown():
    url = "https://f0dd8f12-f639-45ad-b9e7-d6b4cab61154.filesusr.com/ugd/3b8212_2239.pdf"
    assert P.host_publisher(url, "https://www.asepa.gov/") == ("asepa.gov", "found-on page")
    assert P.host_publisher("https://1v3k8d43nmal3vog1f43mbyk-wpengine.netdna-ssl.com/wp-content/a.pdf") == (None, "unknown")


def test_shared_host_list_is_a_readable_file():
    hosts = P.shared_hosts()
    assert "revize.com" in hosts and all(h == h.strip().lower() and not h.startswith("#") for h in hosts)


# ---- the author ----

def test_normalize_one_author_one_key():
    assert P.normalize("Michigan Dept. of Treasury") == P.normalize("MICHIGAN DEPARTMENT OF TREASURY")
    assert P.normalize("State of Wisconsin Elections Commission") == P.normalize("Wisconsin Elections Commission")
    assert P.normalize("U.S. Department of Labor") == P.normalize("United States Department of Labor") \
        == P.normalize("Department of Labor")
    assert P.normalize("New York State Department of Health") == P.normalize("New York Department of Health")
    assert P.normalize("Ohio State University") == "ohio state university"
    assert P.normalize("© ACORD Corporation") == P.normalize("ACORD Corp.")
    assert P.normalize("The University of Florida") == "university of florida"
    assert P.normalize("Town of Collierville, Tennessee") == P.normalize("Collierville, Tennessee")
    assert P.normalize("County of Henrico") == P.normalize("Henrico County")
    assert P.normalize("County of San Diego") == "san diego county"
    assert P.normalize("") is None and P.normalize(None) is None


def test_decide_issuer_then_host_then_unknown():
    assert P.decide("michigan department of treasury", "beavertontownshipmi.gov") == {
        "publisher": "michigan department of treasury", "how": "author"}
    assert P.decide(None, "dgcoks.gov") == {"publisher": "site:dgcoks.gov", "how": "host"}
    assert P.decide(None, None) == {"publisher": None, "how": "unknown"}


def test_issuer_key_built_from_parts_whatever_the_wording():
    k = lambda **r: P.issuer_key({"kind": None, "place": None, "government": None, "body": None, **r})
    # a local government by itself and its state, never its office
    assert k(kind="local government", place="Nebraska", government="Gosper County", body="Highway Department") == \
        "gosper county nebraska"
    assert k(kind="local government", place="California", government="County of San Diego") == \
        k(kind="local government", place="California", government="San Diego County") == "san diego county california"
    # a state agency by place and body, whichever way round it was written
    assert k(kind="state government", place="Hawaii", body="Department of Transportation") == \
        k(kind="state government", place="Hawaii", body="Hawaii Department of Transportation") == \
        "hawaii department of transportation"
    assert k(kind="state government", place="Utah") == "utah"                  # only the state is printed
    # a US federal agency by its body; another country's with the country
    assert k(kind="national government", place="United States", body="Internal Revenue Service") == \
        "internal revenue service"
    assert k(kind="national government", place="Canada", body="Canada Revenue Agency") == "canada revenue agency"
    assert k(kind="organization", place="Virginia", body="Navy Federal Credit Union") == "navy federal credit union"
    assert k(kind="none") is None
    assert P.issuer_key({"author": "Wisconsin Dept. of Revenue"}) == "wisconsin department of revenue"   # old reading


def test_spelling_variants_on_one_site_merge():
    a = lambda key, host, kind="organization", place=None: {"publisher_read": key, "how": "author", "host": host,
                                                             "kind": kind, "place": place}
    rec = {"1": a("navy federal", "navyfederal.org"), **{f"n{i}": a("navy federal credit union", "navyfederal.org")
                                                          for i in range(3)},
           "k1": a("kentucky department of vehicle regulation", "ky.gov", "state government", "Kentucky"),
           "k2": a("kentucky department of vehicle regulation division of motor carriers", "ky.gov", "state government",
                   "Kentucky"),
           # same site, different government: not merged
           "o1": a("office of personnel management", "x.gov", "national government", "United States"),
           "o2": a("arkansas office of personnel management", "x.gov", "state government", "Arkansas"),
           "i0": a("indiana", "in.gov"), "i1": a("indiana department of revenue", "in.gov"),
           "i2": a("indiana election division", "in.gov"),
           "x1": a("aetna", "aetna.com"), "x2": a("aetna health", "other.com")}       # different sites: no merge
    assert P.merge_variants(rec) == {
        "navy federal credit union": "navy federal",
        "kentucky department of vehicle regulation division of motor carriers": "kentucky department of vehicle regulation"}


def test_divisions_join_their_agency_on_any_site_but_not_a_bare_state():
    a = lambda key, host, kind="state government", place="New York": {"publisher_read": key, "how": "author",
                                                                       "host": host, "kind": kind, "place": place}
    rec = {"1": a("new york department of taxation and finance", "tax.ny.gov"),
           "2": a("new york department of taxation and finance office of real property tax services", "town.ny.gov"),
           "3": a("new york", "county.ny.gov"), "4": a("new york department of health", "health.ny.gov"),
           "5": a("new york department of taxation and finance", "x.gov", "local government", "New York"),
           "6": a("department of defense", "dod.gov", "national government", "United States"),
           "7": a("department of defense education activity", "dodea.edu", "national government", "United States")}
    assert P.merge_variants(rec) == {
        "new york department of taxation and finance office of real property tax services":
            "new york department of taxation and finance",
        "department of defense education activity": "department of defense"}


class FakeClient:
    def __init__(self):
        self.calls = []
        self.messages = self

    def parse(self, **kw):
        self.calls.append(kw)
        out = kw["output_format"](title="Form 8825:  Rental Real Estate Income", author="Internal Revenue Service",
                                  author_basis="printed", kind="national government", place="United States",
                                  government=None, body="Internal Revenue Service")
        return SimpleNamespace(parsed_output=out, usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def test_read_form_sends_page_and_text_and_reads_once(blank, tmp_path, monkeypatch):
    monkeypatch.setattr(P, "_CACHE", None)
    cache = tmp_path / "reads.jsonl"
    c = FakeClient()
    r = P.read_form(blank, client=c, cache=cache)
    assert (r["title"], r["author"], r["author_basis"]) == ("Form 8825: Rental Real Estate Income",
                                                            "Internal Revenue Service", "printed")
    kinds = [b["type"] for b in c.calls[0]["messages"][0]["content"]]
    assert kinds == ["image", "text"] and c.calls[0]["model"] == "claude-haiku-4-5"
    sent = c.calls[0]["messages"][0]["content"][1]["text"]
    assert "Rental Real Estate" in sent and "page 2 footer" in sent      # every page's text, not page 1 alone
    assert P.read_form(blank, client=c, cache=cache) == r and len(c.calls) == 1
    monkeypatch.setattr(P, "_CACHE", None)                       # a new run reads the saved line
    assert P.read_form(blank, client=c, cache=cache)["title"] == r["title"] and len(c.calls) == 1
    assert json.loads(cache.read_text().splitlines()[0])["sha"] == P.file_sha(blank)


def test_read_form_text_only_when_asked(blank, tmp_path, monkeypatch):
    monkeypatch.setattr(P, "_CACHE", None)
    c = FakeClient()
    P.read_form(blank, image=False, client=c, cache=tmp_path / "r.jsonl")
    assert [b["type"] for b in c.calls[0]["messages"][0]["content"]] == ["text"]


def test_record_reads_once_and_again_when_the_blank_changes(blank, tmp_path, monkeypatch):
    import yaml
    monkeypatch.setattr(P, "_CACHE", None)
    monkeypatch.setattr(P, "READS", tmp_path / "reads.jsonl")
    bp = {"name": "f8825", "source_pdf_hash": "aaa",
          "x_petey_source": {"url": "https://cms7files.revize.com/bradburyca/Document_center/a.pdf"}}
    p = tmp_path / "f8825.bpt"
    p.write_text(yaml.safe_dump(bp))
    monkeypatch.setattr(P.D, "resolve_blank", lambda bp: blank)
    c, rec = FakeClient(), tmp_path / "about.json"
    got = P.record(["wild__f8825", "not_a_form"], paths={"wild__f8825": p}, client=c, path=rec, log=lambda *a: None)
    assert list(got) == ["wild__f8825"] and len(c.calls) == 1
    a = got["wild__f8825"]
    assert (a["title"], a["publisher"], a["host"], a["how"], a["blank"]) == (
        "Form 8825: Rental Real Estate Income", "internal revenue service", "revize/bradburyca", "author", "aaa")
    assert P.about(rec)["wild__f8825"] == a and a["publisher_read"] == a["publisher"]
    assert (a["kind"], a["body"]) == ("national government", "Internal Revenue Service")
    P.record(["wild__f8825"], paths={"wild__f8825": p}, client=c, path=rec, log=lambda *a: None)
    assert len(c.calls) == 1                                    # read once
    p.write_text(yaml.safe_dump({**bp, "source_pdf_hash": "bbb"}))
    blank.write_bytes(blank.read_bytes() + b"\n%changed")      # a new blank: a new file, read again
    P.record(["wild__f8825"], paths={"wild__f8825": p}, client=c, path=rec, log=lambda *a: None)
    assert len(c.calls) == 2 and P.about(rec)["wild__f8825"]["blank"] == "bbb"


def test_record_keeps_going_when_a_reading_fails(blank, tmp_path, monkeypatch):
    import yaml
    p = tmp_path / "x.bpt"
    p.write_text(yaml.safe_dump({"name": "x", "source_pdf_hash": "a", "x_petey_source": {"url": "https://dgcoks.gov/a.pdf"}}))
    monkeypatch.setattr(P.D, "resolve_blank", lambda bp: blank)

    def boom(*a, **k):
        raise RuntimeError("no network")
    monkeypatch.setattr(P, "read_form", boom)
    got = P.record(["bm__x"], paths={"bm__x": p}, path=tmp_path / "about.json", client=object(), log=lambda *a: None)
    assert got["bm__x"]["title"] is None and got["bm__x"]["publisher"] == "site:dgcoks.gov"


def test_straddles_lists_publishers_on_two_sides():
    rec = {"a": {"publisher": "irs"}, "b": {"publisher": "irs"}, "c": {"publisher": "irs"}, "d": {"publisher": "x"},
           "e": {"publisher": None}, "f": {"publisher": None}}
    side = {"a": "train", "b": "test", "c": "train", "d": "val", "e": "train", "f": "test"}
    assert P.straddles(rec, side) == [{"publisher": "irs", "sides": {"test": ["b"], "train": ["a", "c"]}}]


def test_bulk_forms_of_val_or_test_publishers_are_excluded():
    a = lambda key, host="x.gov", **k: {"publisher": key, "publisher_read": key, "how": "author", "host": host,
                                         "kind": "state government", "place": "Michigan", **k}
    rec = {"t": a("michigan department of treasury"), "r": a("ohio department of taxation", place="Ohio")}
    pool = {"b1": a("michigan department of treasury", "twp.gov", pages=2, fields=40),
            "b2": a("michigan department of treasury local audit division", "twp2.gov", pages=1, fields=10),
            "b3": a("ohio department of taxation", place="Ohio", pages=1, fields=5),
            "b4": {"publisher": None, "publisher_read": None, "how": "unknown", "pages": 1, "fields": 3}}
    got = P.bulk_excluded(rec, pool, {"t": "test", "r": "train"})
    assert got["forms"] == {"b1": "michigan department of treasury", "b2": "michigan department of treasury"}
    assert got["counts"] == {"forms": 2, "pages": 3, "fields": 50} and got["pool"]["forms"] == 4


def test_settle_straddles_moves_each_publisher_to_its_biggest_side():
    rec = {f: {"publisher": "irs"} for f in "abc"} | {"d": {"publisher": "x"}, "e": {"publisher": "x"}}
    side = {"a": "train", "b": "test", "c": "test", "d": "val", "e": "val"}
    moves = P.settle_straddles(rec, side, {"a": 100, "b": 10, "c": 10, "d": 5, "e": 5})
    assert moves == {"b": ("train", "publisher irs on test 2, train 1"), "c": ("train", "publisher irs on test 2, train 1")}
    assert P.straddles(rec, {**side, **{f: s for f, (s, _w) in moves.items()}}) == []


def test_same_words_merge_on_any_site_but_never_across_sides():
    a = lambda key, host, kind="national government", place="United States": {
        "publisher_read": key, "how": "author", "host": host, "kind": kind, "place": place}
    rec = {"1": a("bankruptcy court", "uscourts.gov"), "2": a("bankruptcy courts", "pacer.gov"),
           "3": a("department of treasury", "treasury.gov"), "4": a("treasury department", "irs.gov"),
           "5": a("citizens bank", "citizens.com", "organization", None),
           "6": a("citizens bank na", "cb.com", "organization", None),
           "7": a("georgia superior court", "ga.gov", "state government", "Georgia"),
           "8": a("georgia superior courts", "gsccca.org", "state government", "Georgia"),
           "9": a("new york", "ny.gov", "state government", "New York"),
           "10": a("new york new york", "nyc.gov", "local government", "New York"),
           "11": a("care", "a.org", "organization", None), "12": a("cares", "b.org", "organization", None)}
    side_of = {"1": "test", "2": "test", "3": "train", "4": "train", "7": "test", "8": "train"}
    skipped = []
    got = P.merge_variants(rec, side_of, skipped)
    assert got == {"bankruptcy courts": "bankruptcy court", "department of treasury": "treasury department",
                   "citizens bank na": "citizens bank"}
    assert skipped == [("georgia superior court", "georgia superior courts", ["test", "train"])]
    assert P.merge_variants(rec)["georgia superior courts"] == "georgia superior court"     # no sides: merged
    assert P.same_words("ohio supreme court of ohio") == P.same_words("ohio supreme court")
    assert P.same_words("care") is None
