"""The leakage check's measures (petey_dataset/leakage.py): synthetic pages, no dataset files, no torch."""
import random

import numpy as np
import pytest

from petey_dataset import leakage as LK

PAGE = [(.1, .10, .9, .13, "text"), (.1, .20, .5, .23, "text"), (.55, .20, .9, .23, "text"),
        (.1, .30, .12, .315, "choice"), (.3, .30, .32, .315, "choice"), (.1, .80, .6, .83, "printed")]
OTHER = [(.05, .5, .95, .9, "text")]


def test_wording_same_and_disjoint():
    X = LK.wording_vectors([["name", "address", "city"], ["name", "address", "city"], ["tax", "return", "schedule"]])
    S = (X @ X.T).toarray()
    assert S[0, 1] == pytest.approx(1, abs=1e-6)
    assert S[0, 2] == pytest.approx(0, abs=1e-6)
    best, arg = LK.best_sparse(X[2:], X[:2])
    assert best[0] == pytest.approx(0, abs=1e-6)


def test_vocab_drops_numbers_and_single_letters():
    assert LK.vocab("Line 12: Name of a Person, NAME") == ["line", "name", "of", "person"]


def test_ltsim_identical_is_one_and_unrelated_is_low():
    a = LK.field_array(PAGE)
    assert LK.ltsim(a, a) == pytest.approx(1, abs=1e-6)
    low = LK.ltsim(a, LK.field_array(OTHER))
    assert np.exp(-1) - 1e-9 <= low < 0.8


def test_ltsim_kind_and_position_both_count():
    a = LK.field_array(PAGE)
    relabelled = LK.field_array([f[:4] + ("choice" if f[4] == "text" else "text",) for f in PAGE])
    moved = LK.field_array([(x0, y0 + .3, x1, y1 + .3, k) for x0, y0, x1, y1, k in PAGE if y1 + .3 <= 1])
    assert LK.ltsim(a, relabelled) < 1
    assert LK.ltsim(a, moved) < LK.ltsim(a, a)


def test_field_fakes_stay_on_the_page_and_score_between():
    fk = LK.field_fakes(PAGE, random.Random(1))
    assert set(fk) == {"shift", "shrink", "row", "relabel", "header"}
    a = LK.field_array(PAGE)
    for k, fl in fk.items():
        assert all(0 <= v <= 1 for f in fl for v in f[:4]), k
        assert LK.ltsim(LK.field_array(fl), a) > LK.ltsim(LK.field_array(OTHER), a), k


def test_best_ltsim_finds_the_copy():
    lib = [LK.field_array(OTHER), LK.field_array(PAGE)]
    best, arg = LK.best_ltsim([LK.field_array(PAGE)], lib, workers=1)
    assert arg[0] == 1 and best[0] == pytest.approx(1, abs=1e-6)


def test_ink_by_strip():
    g = np.full((300, 100), 255, np.uint8)
    g[:100] = 0                                    # the top third black
    ink = LK.ink_by_strip(g)
    assert ink[0] == pytest.approx(1) and ink[2] == pytest.approx(0) and ink[4] == pytest.approx(0)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_strips_skip_blank_strips_and_need_two_inked():
    rng = np.random.default_rng(0)
    a = _unit(rng.normal(size=(1, 6, 8)).astype(np.float32))
    b = a.copy()
    b[0, 1] = _unit(rng.normal(size=8))            # a different header strip
    both = np.ones((1, 5), bool)
    assert LK.strip_scores(a, b, both, both)[0, 0] == pytest.approx(1, abs=1e-5)   # median of the other four
    blank = np.array([[True, False, False, False, False]])
    assert np.isnan(LK.strip_scores(a, b, blank, both)[0, 0])                     # one inked strip: no score
    two = np.array([[True, True, False, False, False]])  # the changed header strip and one unchanged
    s = LK.strip_scores(a, b, two, both)[0, 0]
    assert np.isfinite(s) and s < 1                                                # the changed strip counts here


def test_failures_flags_each_measure_at_its_bar():
    rows = [{"page": "a__p1", "wording": LK.BAR_WORDING, "sscd": 0.1, "ltsim": 0.5},
            {"page": "b__p1", "wording": 0.1, "sscd": LK.BAR_SSCD - 0.01, "ltsim": LK.BAR_LTSIM},
            {"page": "c__p1", "wording": 0.1, "sscd": None, "ltsim": 0.5}]
    f = {r["page"]: r["failed"] for r in LK.failures(rows)}
    assert f == {"a__p1": ["wording"], "b__p1": ["ltsim"]}


FMT_A = {"typo": {"arial|10|": 100, "arial|12|b": 20}, "tcol": {"black": 120}, "rules": {"0.5|h": 500, "0.5|v": 200},
         "scol": {"grey": 10}, "fills": {}, "geom": ["letter", False, .06, .06, .05, .05, .3, .2]}
FMT_B = {"typo": {"times|9|": 100}, "tcol": {"colour": 100}, "rules": {"1|h": 300}, "scol": {"colour": 3},
         "fills": {"light": .1}, "geom": ["A4", True, .1, .1, .1, .1, .5, .1]}


def test_formatting_same_is_one_and_unlike_is_low():
    F = LK.Formatting([FMT_A, FMT_A, FMT_B])
    assert F.sim([0], [1])[0] == pytest.approx(1, abs=1e-6)
    parts = F.parts([0], [2])
    assert parts["typography"][0] == 0 and parts["rules"][0] == 0 and parts["palette"][0] == 0
    assert 0 <= F.sim([0], [2])[0] < 0.2
    best, arg = F.best([2], [0, 1])
    assert best[0] == pytest.approx(F.sim([0], [2])[0], abs=1e-6) and arg[0] in (0, 1)
    assert sum(LK.FMT_WEIGHTS.values()) == pytest.approx(1)


def test_formatting_pairs_kinds():
    forms = ["f1", "f1", "f2", "f3", "f4"]; groups = ["g", "g", "g", None, None]
    prs = LK.formatting_pairs(forms, groups, random.Random(0), cap=50)
    assert prs["sibling pages"] == [(0, 1)]
    assert sorted(prs["same format group, other form"]) == [(0, 2), (1, 2)]
    assert all(forms[i] != forms[j] and (groups[i] or forms[i]) != (groups[j] or forms[j]) for i, j in prs["unrelated forms"])


def test_page_formatting_reads_fonts_and_rules():
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open(); page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "Name of applicant", fontname="helv", fontsize=10)
    page.draw_line((72, 110), (540, 110), width=0.5)
    r = LK.page_formatting(page)
    assert r["geom"][0] == "letter" and r["geom"][1] is False
    assert list(r["typo"]) == ["helvetica|10|"] and r["typo"]["helvetica|10|"] == len("Name of applicant")
    assert r["rules"]["0.5|h"] == pytest.approx(468, abs=1)
    assert LK.font_family("ABCDEF+TimesNewRomanPS-BoldMT") == "times" and LK.font_family("Wingdings") == "dingbat"
