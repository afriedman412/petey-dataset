"""The benchmark key takes only forms STRUCTURE VALIDATED (Andrew, 2026-11-04: "structural is all that matters for the
benchmark!"; validated-only forms "leave them out until they get an S")."""
import yaml

from petey_dataset import blueprints as DB, verdicts as DV
from petey_dataset.benchmark import key as bk


def test_only_the_s_puts_a_form_in_the_key(tmp_path, monkeypatch):
    bpt = tmp_path / "form.bpt"
    fields = {"f0": {"type": "string", "widget": {"page": 1, "rect": [0, 0, 50, 8]}}}
    bpt.write_text(yaml.safe_dump({"name": "form", "fields": fields}))
    monkeypatch.setattr(DV, "OUT", tmp_path / "records")
    DV.write_verdicts("t__form", {"blueprint": str(bpt), "form": "form", "blueprint_sha": DB.sha(bpt),
                                  "verdicts": {"f0": {"verdict": "accept"}}})
    v = DV.load_verdicts("t__form")
    assert DV.checked(v, bpt, DB.load(bpt))["validated"]               # every name accepted, no S
    assert not bk.in_key(v, bpt)
    DV.stamp_structure("t__form", bpt, bpt)
    assert bk.in_key(DV.load_verdicts("t__form"), bpt)
    bpt.write_text(bpt.read_text() + "\n# edited\n")                   # changed since: the S is stale
    assert not bk.in_key(DV.load_verdicts("t__form"), bpt)


def test_validated_scraped_forms_are_a_set():
    # Andrew 2026-11-12, "lets give them sides": the scraped sections' validated forms join the key as "scraped"
    from petey_dataset.benchmark.key import _set_of
    for bid in ("bulk__wg_86d2b60b89cd", "wild__wg_00758f7f633d", "safe__wp_1166174"):
        assert _set_of(bid, set(), set()) == "scraped"
    assert _set_of("lib__i130", set(), set()) == "library"
