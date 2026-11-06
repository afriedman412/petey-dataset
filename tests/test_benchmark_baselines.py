"""The outside-method arms (Andrew, 2026-11-05): each service's reply translated into the key's shape, and the runner
(saved replies, pages never sent twice, failed pages sent again, batch jobs, derive, the cost cap). No calls: the
replies are built in the shapes the services document (Anthropic Messages, Gemini GenerateContentResponse, OpenAI
Responses, Azure AnalyzeResult v4, Textract AnalyzeDocument); swap in a real saved reply after a first live page."""
import json

import pymupdf
import pytest

from petey_dataset.benchmark import baselines as B
from petey_dataset.benchmark import services as S

META = {"x0": 0.0, "y0": 0.0, "w": 612.0, "h": 792.0, "img_w": 1583, "img_h": 2048}
ANSWER = {"fields": [{"id": "a", "box": [158.3, 204.8, 316.6, 409.6], "kind": "text"},
                     {"id": "b", "box": [0, 0, 1583, 2048], "kind": "choice"},
                     {"id": "b", "box": [10, 10, 20, 20], "kind": "choice"},          # repeated id: renamed
                     {"id": "c", "box": [1, 2, 3], "kind": "text"},                    # not a box: dropped
                     {"id": "d", "box": [20, 20, 10, 10], "kind": "signature"}],       # corners swapped, odd kind
          "groups": [["a", "b", "zz"], ["c", "d"], ["a"]]}


def test_answer_in_pixels_to_points():
    p = S.from_answer(ANSWER, META)
    by = {f["id"]: f for f in p["fields"]}
    assert by["a"]["rect"] == [61.2, 79.2, 122.4, 158.4]
    assert by["b"]["rect"] == [0.0, 0.0, 612.0, 792.0]
    assert "b~2" in by and "c" not in by
    assert by["d"]["rect"][0] < by["d"]["rect"][2] and by["d"]["kind"] == "text"
    assert p["groups"] == [["a", "b"]]        # missing ids out; a group needs two


def test_answer_offset_by_the_page_origin():
    p = S.from_answer({"fields": [{"id": "a", "box": [0, 0, 1583, 2048], "kind": "text"}], "groups": []},
                      {**META, "x0": 10.0, "y0": 20.0})
    assert p["fields"][0]["rect"] == [10.0, 20.0, 622.0, 812.0]


def test_gemini_box_2d_and_thought_parts():
    answer = {"fields": [{"id": "a", "box_2d": [100, 250, 200, 500], "kind": "choice"}], "groups": []}
    raw = {"candidates": [{"finish_reason": "STOP", "content": {"parts": [
        {"text": "thinking...", "thought": True}, {"text": json.dumps(answer)}]}}],
        "usage_metadata": {"prompt_token_count": 1000, "candidates_token_count": 500, "thoughts_token_count": 500}}
    g = S.Gemini("gemini-4-argon")
    assert g.translate(raw, META)["fields"][0]["rect"] == [153.0, 79.2, 306.0, 158.4]   # [ymin, xmin, ymax, xmax]
    assert g.cost(raw, batch=True) == pytest.approx((1000 * 4 + 1000 * 20) / 1e6 / 2)
    with pytest.raises(S.Failed):
        g.translate({"candidates": [{"finish_reason": "MAX_TOKENS", "content": {"parts": [{"text": "{"}]}}]}, META)
    with pytest.raises(S.Failed):
        g.translate({"prompt_feedback": {"block_reason": "SAFETY"}}, META)


def test_claude_reply():
    raw = {"stop_reason": "end_turn", "content": [{"type": "thinking", "thinking": ""},
                                                  {"type": "text", "text": json.dumps(ANSWER)}],
           "usage": {"input_tokens": 4000, "output_tokens": 2000}}
    c = S.Claude("claude-opus-5")
    assert len(c.translate(raw, META)["fields"]) == 4
    assert c.cost(raw, batch=False) == pytest.approx((4000 * 5 + 2000 * 25) / 1e6)
    for stop in ("max_tokens", "refusal"):
        with pytest.raises(S.Failed):
            c.translate({**raw, "stop_reason": stop}, META)


def test_openai_reply():
    raw = {"status": "completed", "error": None, "output": [
        {"type": "reasoning", "summary": []},
        {"type": "message", "content": [{"type": "output_text", "text": json.dumps(ANSWER)}]}],
        "usage": {"input_tokens": 4000, "output_tokens": 3000}}
    o = S.OpenAI("gpt-6.1-sol")
    assert len(o.translate(raw, META)["fields"]) == 4
    with pytest.raises(S.Failed):
        o.translate({**raw, "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}, META)
    with pytest.raises(S.Failed):
        o.translate({**raw, "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]}, META)


def test_request_shapes():
    png = b"\x89PNG fake"
    cp = S.Claude().params(png, META)
    assert cp["model"] == "claude-opus-5" and cp["messages"][0]["content"][0]["type"] == "image"
    assert "1583 x 2048 pixels" in cp["messages"][0]["content"][1]["text"]
    assert "in pixels of this image" in cp["messages"][0]["content"][1]["text"]
    ob = S.OpenAI().body(png, META)
    assert ob["input"][0]["content"][0]["detail"] == "original" and ob["text"]["format"]["strict"]
    gr = S.Gemini().request(png, META)
    part = gr["contents"][0]["parts"][0]
    assert part["media_resolution"]["level"] == "MEDIA_RESOLUTION_ULTRA_HIGH" and part["inline_data"]["data"] == png
    sch = gr["config"]["response_schema"]
    assert "box_2d" in sch["properties"]["fields"]["items"]["properties"] and "additionalProperties" not in json.dumps(sch)
    assert sch["propertyOrdering"] == ["fields", "groups"] and gr["config"]["max_output_tokens"] >= 32000
    assert "0-1000" in gr["contents"][0]["parts"][1]["text"]
    # the prompt is the same for every model but for how a box is written
    strip = lambda t: t.replace(S.BOX_PIXELS, "").replace(S.BOX_2D, "")  # noqa: E731
    assert strip(cp["messages"][0]["content"][1]["text"]) == strip(gr["contents"][0]["parts"][1]["text"])


def test_azure_reply():
    raw = {"pages": [{"pageNumber": 1, "unit": "inch", "width": 8.5, "height": 11,
                      "selectionMarks": [{"state": "unselected", "polygon": [1, 1, 1.2, 1, 1.2, 1.2, 1, 1.2]}]}],
           "keyValuePairs": [
               {"key": {"content": "Name"}, "value": {"content": "", "boundingRegions": [
                   {"pageNumber": 1, "polygon": [2, 2, 4, 2, 4, 2.25, 2, 2.25]}]}},
               {"key": {"content": "Yes"}, "value": {"content": ":unselected:", "boundingRegions": [
                   {"pageNumber": 1, "polygon": [1, 1, 1.2, 1, 1.2, 1.2, 1, 1.2]}]}},     # the mark again
               {"key": {"content": "Alone"}}]}                                             # a key with no value
    p = S.Azure.translate(raw, META)
    assert [(f["kind"], f["rect"]) for f in p["fields"]] == [("choice", [72.0, 72.0, 86.4, 86.4]),
                                                            ("text", [144.0, 144.0, 288.0, 162.0])]
    assert p["groups"] == []


def test_textract_reply():
    bb = lambda left, top, w, h: {"Geometry": {"BoundingBox": {"Left": left, "Top": top, "Width": w, "Height": h}}}  # noqa: E731
    raw = {"Blocks": [
        {"Id": "k1", "BlockType": "KEY_VALUE_SET", "EntityTypes": ["KEY"], **bb(0.1, 0.1, 0.1, 0.02)},
        {"Id": "v1", "BlockType": "KEY_VALUE_SET", "EntityTypes": ["VALUE"], **bb(0.25, 0.1, 0.5, 0.02)},
        {"Id": "v2", "BlockType": "KEY_VALUE_SET", "EntityTypes": ["VALUE"], **bb(0.5, 0.5, 0.03, 0.02),
         "Relationships": [{"Type": "CHILD", "Ids": ["s1"]}]},
        {"Id": "s1", "BlockType": "SELECTION_ELEMENT", "SelectionStatus": "NOT_SELECTED", **bb(0.5, 0.5, 0.02, 0.02)}]}
    p = S.Textract.translate(raw, META)
    assert [f["kind"] for f in p["fields"]] == ["choice", "text"]
    assert p["fields"][1]["rect"] == [153.0, 79.2, 459.0, 95.04]


# ---- the runner, with a stand-in service
def _key(tmp_path, n=3):
    key = tmp_path / "key"
    (key / "pages").mkdir(parents=True)
    for k in range(n):
        doc = pymupdf.open()
        doc.new_page(width=612, height=792)
        doc.save(str(key / "pages" / f"p{k}.pdf"))
    (key / "index.json").write_text(json.dumps([{"page_id": f"p{k}", "set": "x"} for k in range(n)]))
    return key


class Fake(S.Claude):
    def __init__(self, batch=False):
        super().__init__("claude-opus-5")
        self.batch, self.chunk, self.sent, self.ready = batch, 2, [], False

    def call(self, png, meta):
        self.sent.append(meta)
        bad = len(self.sent) == 1 and self.fail_first
        return {"stop_reason": "max_tokens" if bad else "end_turn", "usage": {"input_tokens": 10, "output_tokens": 10},
                "content": [{"type": "text", "text": json.dumps(ANSWER)}]}

    def submit(self, items):
        self.sent += [cid for cid, _, _ in items]
        return f"job{len(self.sent)}"

    def poll(self, job):
        if not self.ready:
            return None
        return {"p0": self.call(None, {}), "p1": {"error": "errored"}}


@pytest.fixture
def arm(tmp_path):
    a = B.Arm("claude-opus-5", _key(tmp_path), tmp_path / "out", tmp_path / "raw")
    a.svc = Fake()
    a.svc.fail_first = False
    return a


def test_runner_sends_each_page_once_and_retries_failures(arm):
    arm.svc.fail_first = True
    pages = B.key_pages(arm.key)
    assert arm.run(pages, procs=1) == 0
    assert len(arm.svc.sent) == 3 and len(arm.done()) == 2                     # one cut off
    assert len(list((arm.raw / "_failed").glob("*.json"))) == 1
    assert arm.run(pages, procs=1) == 0 and len(arm.svc.sent) == 4            # only the failed page again
    assert len(arm.done()) == 3 and not list((arm.raw / "_failed").glob("*.json"))
    assert arm.run(pages, procs=1) == 0 and len(arm.svc.sent) == 4            # nothing left
    pred = json.loads((arm.pred / "p0.json").read_text())
    assert pred["groups"] == [["a", "b"]]
    rec = json.loads((arm.raw / "p0.json").read_text())
    assert rec["meta"]["img_w"] == 1583 and rec["meta"]["img_h"] == 2048       # letter page, long edge 2048
    assert rec["prompt"] == S.PROMPT_VERSION                                   # which prompt made the reply
    rows = [json.loads(x) for x in arm.log.read_text().splitlines()]
    assert sum(1 for r in rows if r.get("error")) == 1 and all("cost" in r for r in rows)


def test_derive_rewrites_from_the_saved_replies(arm):
    arm.run(B.key_pages(arm.key), procs=1)
    (arm.pred / "p0.json").unlink()
    sent = len(arm.svc.sent)
    assert arm.derive() == 0
    assert (arm.pred / "p0.json").exists() and len(arm.svc.sent) == sent


def test_cost_cap(arm, monkeypatch):
    monkeypatch.setattr(B, "CAP", 0.0001)
    assert arm.run(B.key_pages(arm.key), procs=1) == 1 and not arm.svc.sent
    assert arm.run(B.key_pages(arm.key), yes=True, procs=1) == 0 and len(arm.svc.sent) == 3


def test_batch_jobs(arm):
    arm.svc.batch = True
    arm.run(B.key_pages(arm.key))
    assert len(arm.jobs()) == 2 and arm.pending() == {"p0", "p1", "p2"}       # chunks of 2
    assert arm.run(B.key_pages(arm.key)) == 0 and len(arm.jobs()) == 2        # pages in a job are not sent again
    assert arm.collect() == (0, 2)
    arm.svc.ready = True
    kept, running = arm.collect()
    assert (kept, running) == (1, 0) and not arm.jobs()
    assert arm.done() == {"p0"} and (arm.raw / "_failed" / "p1.json").exists()
    assert json.loads((arm.raw / "p0.json").read_text())["mode"] == "batch"
    assert arm.todo(B.key_pages(arm.key)) == ["p1", "p2"]                     # the errored page and the lost one


def test_service_names():
    assert isinstance(S.service("claude-sonnet-5"), S.Claude)
    assert isinstance(S.service("gemini-3.8-flash"), S.Gemini)
    assert isinstance(S.service("gpt-6.1-terra"), S.OpenAI)
    assert isinstance(S.service("azure-layout"), S.Azure) and isinstance(S.service("textract-forms"), S.Textract)
    with pytest.raises(ValueError):
        S.service("ffdnet-s")


def test_gemini_keeps_one_client(monkeypatch):
    """A Gemini client nothing holds is closed when collected, before its request goes (2026-11-05, first live run)."""
    import sys
    import types as T
    made = []
    genai = T.SimpleNamespace(Client=lambda api_key: made.append(api_key) or object())
    monkeypatch.setitem(sys.modules, "google", T.SimpleNamespace(genai=genai))
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    g = S.Gemini()
    assert g._client() is g._client() and made == ["k"]


def test_gemini_one_client_across_threads(monkeypatch):
    import sys
    import threading
    import time as tm
    import types as T
    made = []

    def client(api_key):
        tm.sleep(0.05)
        made.append(api_key)
        return object()
    genai = T.SimpleNamespace(Client=client)
    monkeypatch.setitem(sys.modules, "google", T.SimpleNamespace(genai=genai))
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    g, got = S.Gemini(), []
    ts = [threading.Thread(target=lambda: got.append(g._client())) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(made) == 1 and len({id(c) for c in got}) == 1


def test_an_answer_outside_the_schema_fails():
    """Gemini's batch replies of 2026-11-05: fields as strings ("1: [81, 865, 98, 880] choice"), flattened lists."""
    for answer in ({"fields": ["1: [81, 865, 98, 880] choice"]}, {"fields": ["id", "box_2d", "kind", 0, "f1", 65]},
                   ["not", "an", "object"]):
        with pytest.raises(S.Failed):
            S.from_answer(answer, META)
    raw = {"candidates": [{"finish_reason": "STOP", "content": {"parts": [{"text": json.dumps({"fields": ["x"]})}]}}]}
    assert S.Gemini().translate.__self__ is not None
    with pytest.raises(S.Failed):
        S.Gemini().translate(raw, META)



def test_azure_with_its_empty_table_cells():
    raw = {"pages": [{"pageNumber": 1, "width": 8.5, "height": 11,
                      "selectionMarks": [{"state": "unselected", "polygon": [1, 1, 1.2, 1, 1.2, 1.2, 1, 1.2]}]}],
           "keyValuePairs": [],
           "tables": [{"cells": [
               {"content": "Name", "boundingRegions": [{"pageNumber": 1, "polygon": [2, 2, 4, 2, 4, 2.25, 2, 2.25]}]},
               {"content": "", "boundingRegions": [{"pageNumber": 1, "polygon": [4, 2, 6, 2, 6, 2.25, 4, 2.25]}]},
               {"content": " ", "boundingRegions": [{"pageNumber": 1, "polygon": [1, 1, 1.2, 1, 1.2, 1.2, 1, 1.2]}]},
               {"content": ""}]}]}                                     # over the mark: dropped; no region: dropped
    p = S.AzureCells.translate(raw, META)
    assert [(f["kind"], f["rect"]) for f in p["fields"]] == [("choice", [72.0, 72.0, 86.4, 86.4]),
                                                            ("text", [288.0, 144.0, 432.0, 162.0])]
    assert S.Azure.translate(raw, META)["fields"] == p["fields"][:1]


def test_a_derived_arm_reads_the_others_replies_and_is_never_sent(tmp_path):
    a = B.Arm("azure-layout-cells", _key(tmp_path), tmp_path / "out", tmp_path / "raw")
    assert a.raw == tmp_path / "raw" / "azure-layout" and a.pred == tmp_path / "out" / "azure-layout-cells"
    assert a.run(B.key_pages(a.key)) == 1 and not (tmp_path / "raw").exists()



def test_the_prompt_of_2026_11_06():
    """Andrew: data that could go anywhere on the blank (office use), and printed = signatures and initials only."""
    t = S.Claude().params(b"x", META)["messages"][0]["content"][1]["text"]
    assert "where information could be entered" in t and "office-use boxes" in t
    assert "printed name" not in t and '"printed" for a signature or initials' in t
    assert "person filling in" not in t
