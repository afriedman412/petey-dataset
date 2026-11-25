"""The flat-structure benchmark's key and scorer (eval/benchmark_key.py, eval/benchmark_score.py; 2026-10-30): fields
found, typed right, grouped, splits combined."""
from petey_dataset.benchmark import key as K
from petey_dataset.benchmark import score as S
from petey_dataset import blueprints as DB


def _page():
    """A date in three boxes (one value), a name line, a Yes / No group, a lone checkbox."""
    return {"fields": [{"id": "m", "rect": [100, 100, 120, 112], "kind": "text"},
                       {"id": "d", "rect": [122, 100, 142, 112], "kind": "text"},
                       {"id": "y", "rect": [144, 100, 184, 112], "kind": "text"},
                       {"id": "nm", "rect": [100, 130, 300, 142], "kind": "text"},
                       {"id": "yes", "rect": [100, 160, 108, 168], "kind": "choice"},
                       {"id": "no", "rect": [130, 160, 138, 168], "kind": "choice"},
                       {"id": "x", "rect": [100, 200, 108, 208], "kind": "choice"}],
            "groups": [["m", "d", "y"], ["yes", "no"]]}

class TestScore:
    def test_key_against_itself_is_perfect(self):
        k = _page()
        c = S.score_page(k, k)
        assert c["found_hit"] == c["found_key"] == c["found_found"] == 5 and c["kind_right"] == 5
        assert c["group_tp"] == 1 and c["group_fp"] == c["group_fn"] == 0 and c["group_exact"] == c["group_key"] == 1
        assert c["split_hit"] == c["split_key"] == 1 and c["split_found_hit"] == c["split_found"] == 1

    def test_one_box_over_the_whole_date_is_the_same_value(self):
        k = _page()
        p = _page()
        p["fields"] = [f for f in p["fields"] if f["id"] not in ("m", "d", "y")] + \
            [{"id": "date", "rect": [100, 100, 184, 112], "kind": "text"}]
        p["groups"] = [["yes", "no"]]
        c = S.score_page(k, p)
        assert c["found_hit"] == 5 and c["split_hit"] == 1 and c["split_found"] == 0

    def test_date_parts_found_but_not_combined_miss_the_value(self):
        k = _page()
        p = _page()
        p["groups"] = [["yes", "no"]]
        c = S.score_page(k, p)
        assert c["found_hit"] == 4 and c["found_found"] == 7 and c["split_hit"] == 0

    def test_date_parts_found_loose_count_as_boxes(self):
        k = _page()
        p = _page()
        p["groups"] = [["yes", "no"]]
        c = S.score_page(k, p)
        assert c["box_hit"] == c["box_key"] == c["box_found"] == 7

    def test_one_key_box_handed_in_as_joined_pieces_costs_boxes_not_fields(self):
        k = _page()
        p = _page()
        p["fields"] = [f for f in p["fields"] if f["id"] != "nm"] + \
            [{"id": "nm1", "rect": [100, 130, 200, 142], "kind": "text"},
             {"id": "nm2", "rect": [200, 130, 300, 142], "kind": "text"}]
        p["groups"] = p["groups"] + [["nm1", "nm2"]]
        c = S.score_page(k, p)
        assert c["found_hit"] == c["found_key"] == 5 and c["found_found"] == 5
        assert c["box_key"] == 7 and c["box_found"] == 8 and c["box_hit"] == 7

    def test_combining_two_separate_answers_is_not_a_split(self):
        k = _page()
        p = _page()
        p["groups"] = [["m", "d", "y", "nm"], ["yes", "no"]]
        c = S.score_page(k, p)
        assert c["split_found"] == 1 and c["split_found_hit"] == 0 and c["split_hit"] == 0

    def test_loose_choice_boxes_lose_the_group(self):
        k = _page()
        p = _page()
        p["groups"] = [["m", "d", "y"]]
        c = S.score_page(k, p)
        assert c["found_hit"] == 5 and c["group_fn"] == 1 and c["group_tp"] == 0 and c["group_exact"] == 0

    def test_a_group_with_an_extra_box_is_not_rebuilt_exactly(self):
        k = _page()
        p = _page()
        p["groups"] = [["m", "d", "y"], ["yes", "no", "x"]]
        c = S.score_page(k, p)
        assert c["group_tp"] == 1 and c["group_fp"] == 2 and c["group_exact"] == 0

    def test_wrong_kind_is_found_but_typed_wrong(self):
        k = _page()
        p = _page()
        p["fields"] = [{**f, "kind": "text"} if f["id"] == "x" else f for f in p["fields"]]
        c = S.score_page(k, p)
        assert c["found_hit"] == 5 and c["kind_right"] == 4

    def test_box_drawn_off_by_a_little_still_matches(self):
        k = _page()
        p = _page()
        p["fields"] = [{**f, "rect": [f["rect"][0] + 1, f["rect"][1], f["rect"][2] + 1, f["rect"][3] + 1]}
                       for f in p["fields"]]
        assert S.score_page(k, p)["found_hit"] == 5

    def test_an_open_line_matches_whatever_the_height(self):
        """2026-11-20 (agreed 11-16): on an underline nothing sets a field's height; a box over the same stretch of
        the line matches (overlap 0.42), and the plain overlap count is kept alongside."""
        k = {"fields": [{"id": "a", "rect": [100, 100, 300, 124], "kind": "text", "open": True}], "groups": []}
        p = {"fields": [{"id": "a", "rect": [100, 114, 300, 124], "kind": "text"}], "groups": []}
        c = S.score_page(k, p)
        assert c["found_hit"] == c["box_hit"] == 1 and c["found_hit_iou"] == 0

    def test_a_drawn_box_is_plain_overlap(self):
        """The same short band in a field the page draws a box around is not the field; nor is a partial box inside
        it (the 11-02 inside / same-line tests are retired)."""
        k = {"fields": [{"id": "a", "rect": [100, 100, 300, 124], "kind": "text"}], "groups": []}
        for found in ([100, 114, 300, 124], [100, 100, 180, 124]):
            p = {"fields": [{"id": "b", "rect": found, "kind": "text"}], "groups": []}
            assert S.score_page(k, p)["found_hit"] == 0

    def test_an_open_line_needs_most_of_its_width(self):
        k = {"fields": [{"id": "a", "rect": [100, 100, 300, 112], "kind": "text", "open": True}], "groups": []}
        for found, hit in (([110, 90, 300, 112], 1),       # 95% of the width, taller: the line
                           ([100, 90, 220, 112], 0),       # 60% of the width: part of the line
                           ([100, 90, 500, 112], 0)):      # twice as wide: the line and more
            p = {"fields": [{"id": "b", "rect": found, "kind": "text"}], "groups": []}
            assert S.score_page(k, p)["found_hit"] == hit, found

    def test_a_box_on_another_line_does_not_match(self):
        k = {"fields": [{"id": "a", "rect": [100, 100, 300, 112], "kind": "text", "open": True}], "groups": []}
        p = {"fields": [{"id": "b", "rect": [100, 108, 300, 132], "kind": "text"}], "groups": []}
        assert S.score_page(k, p)["found_hit"] == 0

    def test_the_old_lenient_match_is_kept_for_training_labels(self):
        """eval/type_train.py and its kin call match(keys, found, IOU) for labels: the 11-02 tests still apply there."""
        assert S.match({"k": [0, 0, 50, 30]}, {"f": [38, 0, 50, 30]}, S.IOU) == {"f": "k"}
        assert S.match({"k": [0, 0, 50, 30]}, {"f": [38, 0, 50, 30]}, S.IOU, loose=False) == {}

    def test_no_prediction_scores_zero(self):
        c = S.score_page(_page(), None)
        assert c["found_hit"] == 0 and c["found_key"] == 5 and c["split_key"] == 1

def _boxes(groups: list, lone: tuple = ()) -> dict:
    """A page of 8 pt checkboxes: `groups` lists of (id, x, y), `lone` (id, x, y) boxes in no group."""
    fields = [{"id": i, "rect": [x, y, x + 8, y + 8], "kind": "choice"} for g in groups for i, x, y in g]
    fields += [{"id": i, "rect": [x, y, x + 8, y + 8], "kind": "choice"} for i, x, y in lone]
    return {"fields": fields, "groups": [[i for i, _, _ in g] for g in groups]}


def _row(prefix: str, n: int, y: float = 100, step: float = 20) -> list:
    return [(f"{prefix}{k}", 100 + step * k, y) for k in range(n)]


def _regroup(page: dict, groups: list) -> dict:
    return {**page, "groups": groups}


def _b3(c, pre="grp_found_"):
    return c[pre + "b3_p_sum"] / c[pre + "b3_p_n"], c[pre + "b3_r_sum"] / c[pre + "b3_r_n"]


def _muc(c, pre="grp_found_"):
    return c[pre + "muc_p_num"] / c[pre + "muc_p_den"], c[pre + "muc_r_num"] / c[pre + "muc_r_den"]


class TestGroupMetrics:
    """docs/GROUPING_METRICS.md (2026-11-20): B-cubed, joins (MUC), exact groups; by size, joins by gap, proximity."""

    def test_key_against_itself_is_perfect(self):
        k = _boxes([_row("a", 6), _row("b", 2, y=200)], lone=[("x", 100, 300)])
        c = S.score_page(k, k)
        for pre in ("grp_found_", "grp_all_"):
            assert _b3(c, pre) == (1.0, 1.0) and _muc(c, pre) == (1.0, 1.0)
            assert c[pre + "exact_hit"] == c[pre + "exact_r_n"] == c[pre + "exact_p_n"] == 2
        assert c["grp_key_boxes"] == 8 and c["grp_all_muc_r_den"] == 6

    def test_twelve_boxes_found_as_three_groups_of_four(self):
        k = _boxes([_row("a", 12)])
        ids = [f"a{n}" for n in range(12)]
        c = S.score_page(k, _regroup(k, [ids[:4], ids[4:8], ids[8:]]))
        p, r = _b3(c)
        assert p == 1.0 and abs(r - 1 / 3) < 1e-9
        assert _muc(c) == (1.0, 9 / 11)
        assert c["grp_found_exact_hit"] == 0 and c["grp_found_exact_p_n"] == 3

    def test_eleven_and_one_beats_six_and_six_on_b_cubed_not_on_joins(self):
        k = _boxes([_row("a", 12)])
        ids = [f"a{n}" for n in range(12)]
        c1 = S.score_page(k, _regroup(k, [ids[:11]]))
        c2 = S.score_page(k, _regroup(k, [ids[:6], ids[6:]]))
        assert abs(_b3(c1)[1] - 122 / 144) < 1e-9 and abs(_b3(c2)[1] - 0.5) < 1e-9
        assert _muc(c1)[1] == _muc(c2)[1] == 10 / 11

    def test_two_questions_merged_cost_b_cubed_more_than_joins(self):
        k = _boxes([_row("a", 6), _row("b", 6, y=200)])
        c = S.score_page(k, _regroup(k, [[f"a{n}" for n in range(6)] + [f"b{n}" for n in range(6)]]))
        p, r = _b3(c)
        assert r == 1.0 and abs(p - 0.5) < 1e-9
        assert _muc(c) == (10 / 11, 1.0)

    def test_a_grouped_junk_box_costs_precision_with_finding_only(self):
        k = _boxes([_row("a", 2)])
        p = _boxes([_row("a", 2) + [("junk", 500, 100)]])
        c = S.score_page(k, p)
        assert _b3(c, "grp_found_") == (1.0, 1.0)
        bp, br = _b3(c, "grp_all_")
        assert br == 1.0 and abs(bp - 5 / 9) < 1e-9          # 2/3, 2/3 and the junk box's 1/3
        assert c["grp_found_exact_hit"] == 1 and c["grp_all_exact_hit"] == 0

    def test_a_missed_box_costs_recall_with_finding_only(self):
        k = _boxes([_row("a", 3)])
        p = _boxes([_row("a", 2)])
        c = S.score_page(k, p)
        assert _b3(c, "grp_found_") == (1.0, 1.0) and _muc(c, "grp_found_") == (1.0, 1.0)
        assert _muc(c, "grp_all_") == (1.0, 1 / 2) and abs(_b3(c, "grp_all_")[1] - 5 / 9) < 1e-9

    def test_by_group_size(self):
        k = _boxes([_row("a", 2), _row("b", 12, y=200)])
        c = S.score_page(k, _regroup(k, [["a0", "a1"]]))
        assert c["grp_found_size_2_b3_r_sum"] / c["grp_found_size_2_b3_r_n"] == 1.0
        assert abs(c["grp_found_size_10+_b3_r_sum"] / c["grp_found_size_10+_b3_r_n"] - 1 / 12) < 1e-9

    def test_joins_by_gap(self):
        """Adjacent boxes (gap 0.5 box heights) joined; two options 25 box heights apart left loose."""
        k = _boxes([[("a0", 100, 100), ("a1", 112, 100)], [("b0", 100, 300), ("b1", 308, 300)]])
        c = S.score_page(k, _regroup(k, [["a0", "a1"]]))
        assert c["grp_join_<1_key"] == c["grp_join_<1_made"] == 1
        assert c["grp_join_10+_key"] == c["grp_join_10+_found"] == 1 and c["grp_join_10+_made"] == 0
        assert S._joins(["a", "b", "c"], {"a": [0, 0, 8, 8], "b": [100, 0, 108, 8], "c": [12, 0, 20, 8]}) == \
            [("a", "c", 0.5), ("c", "b", 10.0)]

    def test_boxes_proximity_misleads(self):
        """Two Yes / No questions stacked close: each Yes sits nearer the other question's Yes than its own No."""
        k = _boxes([[("y1", 100, 100), ("n1", 140, 100)], [("y2", 100, 112), ("n2", 140, 112)]])
        assert S.score_page(k, k)["grp_mislead_key"] == 4
        c = S.score_page(k, _regroup(k, [["y1", "y2"], ["n1", "n2"]]))      # grouped by proximity: all wrong
        assert c["grp_found_mislead_b3_p_sum"] / c["grp_found_mislead_b3_p_n"] == 0.5
        spaced = _boxes([[("y1", 100, 100), ("n1", 112, 100)], [("y2", 100, 200), ("n2", 112, 200)]])
        assert S.score_page(spaced, spaced)["grp_mislead_key"] == 0

    def test_report_has_the_grouping_lines(self):
        k = _boxes([_row("a", 3)])
        lines = S.report(S.score_page(k, k))
        for head in ("grouped, B-cubed", "joins (MUC)", "exact groups", "by group size", "joins by gap",
                     "proximity misleads", "grouped (pairs)"):
            assert any(ln.strip().startswith(head) for ln in lines), head

class TestKey:
    BP = {"fields": {
        "yn": {"x_petey_id": "1", "type": "category", "widgets": {
            "yes": {"page": 1, "rect": [10, 10, 18, 18], "widget_type": "checkbox"},
            "no": {"page": 1, "rect": [30, 10, 38, 18], "widget_type": "checkbox"}}},
        "xbox": {"x_petey_id": "2", "type": "boolean", "widget": {"page": 1, "rect": [50, 10, 58, 18],
                                                                  "widget_type": "text"}},
        "sig": {"x_petey_id": "3", "type": "string", "widget": {"page": 1, "rect": [10, 50, 200, 70],
                                                                "widget_type": "signature"}},
        "mm": {"x_petey_id": "4", "type": "string", "widget": {"page": 2, "rect": [10, 10, 30, 20],
                                                               "widget_type": "text"}},
        "dd": {"x_petey_id": "5", "type": "string", "widget": {"page": 2, "rect": [32, 10, 52, 20],
                                                               "widget_type": "text"}}}}

    def test_kinds_groups_and_split_fields(self):
        keys = K.page_keys(self.BP, entities=[{"fields": ["4", "5"]}])
        kinds = {f["id"]: f["kind"] for f in keys[1]["fields"]}
        assert kinds == {"1.yes": "choice", "1.no": "choice", "2": "choice", "3": "text"}
        assert keys[1]["groups"] == [["1.yes", "1.no"]]
        assert keys[2]["groups"] == [["4", "5"]]

    def test_types_follow_the_page(self):
        """2026-11-01: what looks like a checkbox is one (a Y / N text box, an option group drawn as text boxes);
        comb cells, a text group's boxes and printed fields keep their type."""
        def t(code, rect, **kw):
            return {"x_petey_id": code, "type": "string", "widget": {"page": 1, "rect": rect, "widget_type": "text"},
                    **kw}
        fields = {
            "yn": t("1", [10, 10, 20, 20]),                                   # a lone Y / N box
            "opts": {"x_petey_id": "2", "type": "category", "widgets": {      # options drawn as text widgets
                "a": {"page": 1, "rect": [10, 40, 30, 50], "widget_type": "text"},
                "b": {"page": 1, "rect": [40, 40, 60, 50], "widget_type": "text"}}},
            "c1": t("3", [100, 100, 110, 110]), "c2": t("4", [110, 100, 120, 110]),   # a comb of three cells
            "c3": t("5", [120.5, 100, 130.5, 110]),
            "mm": t("6", [10, 200, 20, 210]), "dd": t("7", [30, 200, 40, 210]),       # a date in two boxes
            "ini": t("8", [10, 300, 20, 310], x_petey_printed={"source": "review"}),  # an initials box
            "name": t("9", [10, 400, 200, 412])}
        k = K.page_keys({"fields": fields}, entities=[{"fields": ["6", "7"]}])[1]
        assert {f["id"]: f["kind"] for f in k["fields"]} == {
            "1": "choice", "2.a": "choice", "2.b": "choice", "3": "text", "4": "text", "5": "text",
            "6": "text", "7": "text", "8": "printed", "9": "text"}

    def test_checkboxes_spaced_along_a_line_are_not_a_comb(self):
        rects = {"a": [10, 10, 20, 20], "b": [40, 10, 50, 20], "c": [70, 10, 80, 20]}
        assert K.comb_cells(rects) == set()
        assert K.comb_cells({**rects, "d": [20, 10, 30, 20], "e": [30.5, 10, 40, 20]}) == {"a", "d", "e", "b"}

    def test_key_built_from_a_blueprint_scores_perfect_against_itself(self):
        for k in K.page_keys(self.BP, entities=[{"fields": ["4", "5"]}]).values():
            c = S.score_page(k, k)
            assert c["found_hit"] == c["found_key"] and c["kind_right"] == c["found_hit"]
            assert c["split_hit"] == c["split_key"]

class TestPrinted:
    """The third field type (Andrew, 2026-10-31): printed = expected to be hand-written (signatures, initials,
    printed names)."""

    @staticmethod
    def _signed():
        k = _page()
        k["fields"].append({"id": "sig", "rect": [100, 240, 300, 256], "kind": "printed"})
        return k

    def test_key_against_itself_types_the_signature_printed(self):
        c = S.score_page(self._signed(), self._signed())
        assert c["kind_right"] == c["found_hit"] == 6
        assert c["type_printed_key"] == c["type_printed_found"] == c["type_printed_hit"] == 1
        assert c["type_text_key"] == 2 and c["type_choice_key"] == 3

    def test_a_signature_found_as_text_is_found_but_typed_wrong(self):
        p = self._signed()
        p["fields"] = [{**f, "kind": "text"} if f["id"] == "sig" else f for f in p["fields"]]
        c = S.score_page(self._signed(), p)
        assert c["found_hit"] == 6 and c["kind_right"] == 5
        assert c["type_printed_hit"] == 0 and c["type_printed_found"] == 0 and c["type_text_found"] == 3

    def test_printed_fields_in_a_group_make_one_printed_value(self):
        k = self._signed()
        k["fields"].append({"id": "sig2", "rect": [302, 240, 400, 256], "kind": "printed"})
        k["groups"].append(["sig", "sig2"])
        c = S.score_page(k, k)
        assert c["type_printed_key"] == 1 and c["split_key"] == 2 and c["split_hit"] == 2

    def test_report_has_a_line_a_type(self):
        lines = S.report(S.score_page(self._signed(), self._signed()))
        assert sum(ln.strip().startswith(("text ", "choice ", "printed ")) for ln in lines) == 3

    def test_key_types_tagged_text_fields_printed(self):
        sig = {"x_petey_id": "1_1", "type": "string", "x_petey_printed": {"source": "review"},
               "widget": {"page": 1, "rect": [0, 0, 100, 12], "widget_type": "text"}}
        box = {"x_petey_id": "1_2", "type": "boolean", "x_petey_printed": {"source": "review"},
               "widget": {"page": 1, "rect": [0, 20, 8, 28], "widget_type": "checkbox"}}
        nm = {"x_petey_id": "1_3", "type": "string", "widget": {"page": 1, "rect": [0, 40, 100, 52], "widget_type": "text"}}
        k = K.page_keys({"fields": {"sig": sig, "box": box, "nm": nm}})[1]
        assert {f["id"]: f["kind"] for f in k["fields"]} == {"1_1": "printed", "1_2": "choice", "1_3": "text"}

class TestPrintedCandidates:
    def test_caption_words_beside_and_below(self):
        import benchmark_printed as P
        words = [(20, 100, 80, 110, "Signature"), (100, 125, 160, 135, "Printed"), (162, 125, 200, 135, "Name"),
                 (20, 160, 80, 170, "Middle"), (82, 160, 120, 170, "Initial")]
        assert P.SAYS.search(P.caption(words, [90, 98, 300, 112]))          # on its line, to the left
        assert P.SAYS.search(P.caption(words, [100, 110, 300, 122]))        # the words just below
        assert not P.SAYS.search(P.caption(words, [130, 158, 200, 172]))    # "Middle Initial" is not initials

    def test_names(self):
        import benchmark_printed as P
        assert P.name_says("applicant_signature") and P.name_says("witness_printed_nm") and P.name_says("initials")
        assert not P.name_says("signature_dt") and not P.name_says("spouse_middle_initial")
        assert not P.name_says("p2_f24")

class TestTuningSet:
    """`benchmark_key.py --spare` (2026-11-03): the tuning set is the same forms' other pages, never the key's."""
    def test_spare_pages_are_the_ones_the_key_did_not_pick(self):
        keys = {pg: {"fields": [{}] * n} for pg, n in {1: 40, 2: 12, 3: 55, 4: 9, 5: 30}.items()}
        assert K.pick_pages(keys) == [3, 1]
        assert K.pick_pages(keys, spare=True) == [5, 2]            # page 4: under SPARE_MIN fields
        assert not set(K.pick_pages(keys)) & set(K.pick_pages(keys, spare=True))


class TestCells:
    """cells.py (2026-11-20): which key text fields the page draws a box of their own around."""

    @staticmethod
    def _page(tmp_path, gray=0.0):
        import pymupdf
        doc = pymupdf.open()
        pg = doc.new_page(width=612, height=792)
        ink = (gray, gray, gray)
        pg.draw_rect(pymupdf.Rect(100, 100, 300, 130), color=ink, width=0.75)            # a cell, one field
        pg.draw_rect(pymupdf.Rect(100, 200, 400, 230), color=ink, width=0.75)            # a cell, two fields
        pg.draw_line((100, 312), (300, 312), color=ink, width=0.75)                      # an underline
        pg.draw_rect(pymupdf.Rect(100, 400, 300, 420), color=None, fill=(0.88, 0.92, 1))  # a tinted band, no rule
        pg.insert_text((102, 110), "Name", fontsize=7)                                   # a caption in the cell
        p = tmp_path / "page.pdf"
        doc.save(p)
        return p

    FIELDS = [{"id": "cell", "rect": [101, 104, 299, 129], "kind": "text"},
              {"id": "left", "rect": [101, 201, 240, 229], "kind": "text"},
              {"id": "right", "rect": [260, 201, 399, 229], "kind": "printed"},
              {"id": "line", "rect": [100, 300, 300, 312], "kind": "text"},
              {"id": "tint", "rect": [100, 400, 300, 420], "kind": "text"},
              {"id": "box", "rect": [500, 100, 510, 110], "kind": "choice"}]

    def test_open_marks(self, tmp_path):
        from petey_dataset.benchmark import cells
        page = {"fields": [dict(f) for f in self.FIELDS]}
        assert cells.mark_open(page, self._page(tmp_path)) == 4
        assert {f["id"] for f in page["fields"] if f.get("open")} == {"left", "right", "line", "tint"}

    def test_pale_gray_rules_still_close_a_cell(self, tmp_path):
        from petey_dataset.benchmark import cells
        page = {"fields": [dict(f) for f in self.FIELDS]}
        cells.mark_open(page, self._page(tmp_path, gray=0.86))        # gray level ~219: under PALE, over INK
        assert not page["fields"][0].get("open")


def test_default_key_is_the_datasets():
    """The scorer's default key is the dataset's (runs/benchmark/key at the repo root), not a path beside the module
    (2026-11-05: the move into the package left it pointing at petey_dataset/runs/benchmark/key)."""
    import petey_dataset as D
    assert S.KEY == D.KEY and (S.KEY / "index.json").exists()


def test_text_groups_scored_apart_from_choice_groups():
    """2026-11-24: a comb's boxes grouped right score as one text group; grouped wrong they still count as boxes found."""
    from petey_dataset.benchmark.score import score_page, report
    key = {"fields": [{"id": "a", "rect": [0, 0, 10, 10], "kind": "text"}, {"id": "b", "rect": [12, 0, 22, 10], "kind": "text"},
                      {"id": "c", "rect": [24, 0, 34, 10], "kind": "text"}, {"id": "x", "rect": [0, 50, 10, 60], "kind": "choice"},
                      {"id": "y", "rect": [12, 50, 22, 60], "kind": "choice"}],
           "groups": [["a", "b", "c"], ["x", "y"]]}
    right = {"fields": [dict(f) for f in key["fields"]], "groups": [["a", "b", "c"]]}
    c = score_page(key, right)
    assert c["txt_key_groups"] == 1 and c["txt_key_boxes"] == 3 and c["txt_exact_hit"] == 1
    assert c["txt_b3_r_sum"] == 3 and c["txt_b3_p_sum"] == 3 and c["found_hit"] == 3           # the comb, x and y
    loose = {"fields": [dict(f) for f in key["fields"]], "groups": []}
    c = score_page(key, loose)
    assert c["txt_exact_hit"] == 0 and c["txt_b3_r_sum"] == 1 and c["found_hit"] == 2 and c["box_hit"] == 5
    assert any(l.strip().startswith("grouped (text)") for l in report(c))


def test_publisher_cap_weights_each_publisher_at_most_cap_pages_forms_equal():
    from petey_dataset.benchmark.score import publisher_weights, weighted
    pub = {"a": "big", "b": "big", "c": "small"}                       # d has no publisher: its own
    pids = [f"a__p{i}" for i in range(1, 31)] + [f"b__p{i}" for i in range(1, 11)] + ["c__p1", "c__p2", "d__p1"]
    w = publisher_weights(pids, cap=20, publisher_of=pub)
    assert abs(sum(w[p] for p in pids if p[0] in "ab") - 20) < 1e-9          # 40 pages of "big" weigh 20
    assert abs(sum(w[p] for p in pids if p[0] == "a") - 10) < 1e-9           # its two forms equal, whatever their length
    assert abs(sum(w[p] for p in pids if p[0] == "b") - 10) < 1e-9
    assert w["c__p1"] == w["c__p2"] == w["d__p1"] == 1.0                    # under the cap: untouched
    per = {"a__p1": {"found_hit": 2, "found_key": 4}, "c__p1": {"found_hit": 1, "found_key": 1}}
    tot = weighted(per, {"a__p1": 0.5})
    assert tot["found_hit"] == 2.0 and tot["found_key"] == 3.0
