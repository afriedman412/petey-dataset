"""The outside methods the flat-structure benchmark compares against (Andrew, 2026-11-05: "can you build those
adapters"): three VLMs (Claude, Gemini, OpenAI) and two document services (Azure Document Intelligence, AWS
Textract). Each service builds its request for a page, calls it (one page now, or many pages as a batch job for the
VLMs), and translates its saved reply into the key's shape ({fields: [{id, rect, kind}], groups: [[id, ...]]}, rects
in page points). The runner, the saved replies and the cost log are in baselines.py.

The VLMs all get the 2026-11-02 prompt (what a field is, what its box is, the kinds, choice groups and text groups)
with one difference: how a box is written. Claude and OpenAI give pixels of the image sent (Anthropic's advice);
Gemini gives its native box_2d, [ymin, xmin, ymax, xmax] on a 0-1000 grid. Each model runs at its own default
effort. Azure and Textract get the page's flat PDF and give boxes only: no groups, no printed kind.

The SDKs are imported inside the calls, so the translations (and the tests) need none of them."""
from __future__ import annotations

import base64
import json
import os
import threading
from typing import Optional

# list prices, $ per million tokens in / out (checked 2026-11-05; the batch services take half). Gemini 4 Argon is
# $2 / $10 until 2026-11-30 as a promotion and Gemini 3.8 Flash $0.75 / $3.75 until 2026-12-31: the cost log uses
# the regular price.
PRICES = {"claude-opus-5": (5.0, 25.0), "claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5": (2.0, 10.0),
          "gemini-4-argon": (4.0, 20.0), "gemini-3.8-flash": (1.5, 7.5),
          "gpt-6-astra": (10.0, 50.0), "gpt-6.1-sol": (2.0, 10.0), "gpt-6.1-terra": (1.0, 5.0)}
PER_PAGE = {"azure-layout": 10.0 / 1000, "textract-forms": 50.0 / 1000}     # $ a page
BATCH_SHARE = 0.5
_LOCK = threading.Lock()

# the prompt's version, saved with every VLM reply (2026-11-06; replies without one used the 2026-11-02 prompt:
# "every place where the person filling in the form would write, type, tick or sign something", and "printed" for
# a signature, initials or a printed name)
PROMPT_VERSION = "2026-11-06"
PROMPT = """This is one page of a blank form, {w} x {h} pixels. Find every field on it: every place on the blank form \
where information could be entered (written, typed, ticked, signed or stamped), including signature and date lines, \
office-use boxes, and each box of a row of character boxes.

For each field give:
- {box}, the area the answer goes in (not the printed caption). For an answer written on a line, the box runs from \
the line up to the top of the caption beside it. For an answer in a drawn box, the box fills it.
- kind: "choice" for a checkbox or radio button; "printed" for a signature or initials; else "text"

Then give groups, by field id:
- choice groups: the boxes that are options answering one question (e.g. Yes / No)
- text groups: two or more text fields that together hold one value, only for a date, a phone number or an ID \
number split across boxes (e.g. MM / DD / YYYY in three boxes)
Leave a field out of all groups when it belongs to none."""
BOX_PIXELS = "box: [x0, y0, x1, y1] in pixels of this image"
BOX_2D = "box_2d: [ymin, xmin, ymax, xmax] on a 0-1000 scale of this image"


def schema(box: str = "box") -> dict:
    return {"type": "object",
            "properties": {
                "fields": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"},
                                   box: {"type": "array", "items": {"type": "number"}},
                                   "kind": {"type": "string", "enum": ["text", "choice", "printed"]}},
                    "required": ["id", box, "kind"], "additionalProperties": False}},
                "groups": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}},
            "required": ["fields", "groups"], "additionalProperties": False}


def gemini_schema() -> dict:
    """The schema in Gemini's own form (an OpenAPI subset: no additionalProperties), fields in a fixed order."""
    def strip(s):
        s = {k: (strip(v) if isinstance(v, dict) else v) for k, v in s.items() if k != "additionalProperties"}
        if "properties" in s:
            s["properties"] = {k: strip(v) for k, v in s["properties"].items()}
            s["propertyOrdering"] = list(s["properties"])
        return s
    return strip(schema("box_2d"))


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    return [round(min(x0, x1), 2), round(min(y0, y1), 2), round(max(x0, x1), 2), round(max(y0, y1), 2)]


def from_answer(answer: dict, meta: dict, box: str = "box") -> dict:
    """The key's shape from a VLM's JSON answer. `meta`: the page's origin and size in points (x0, y0, w, h) and the
    image's size in pixels (img_w, img_h). Boxes that are not four numbers are dropped; a repeated id is renamed
    (the first keeps it, so groups point at the first); groups keep the ids that exist, two or more."""
    sx, sy = meta["w"] / meta["img_w"], meta["h"] / meta["img_h"]
    if not isinstance(answer, dict) or not all(isinstance(f, dict) for f in answer.get("fields") or []):
        # Gemini's batch service ignored the schema (2026-11-05): fields as strings, flattened lists, other keys
        raise Failed("the answer is not in the schema")
    fields, seen = [], set()
    for k, f in enumerate(answer.get("fields") or []):
        b = f.get(box)
        if not isinstance(b, list) or len(b) != 4 or not all(isinstance(v, (int, float)) for v in b):
            continue
        if box == "box_2d":           # [ymin, xmin, ymax, xmax] on 0-1000
            r = _rect(b[1] / 1000 * meta["w"], b[0] / 1000 * meta["h"], b[3] / 1000 * meta["w"], b[2] / 1000 * meta["h"])
        else:                          # pixels of the image
            r = _rect(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)
        r = [r[0] + meta["x0"], r[1] + meta["y0"], r[2] + meta["x0"], r[3] + meta["y0"]]
        fid = str(f.get("id") or f"f{k}")
        if fid in seen:
            fid = f"{fid}~{k}"
        seen.add(fid)
        kind = f.get("kind") if f.get("kind") in ("text", "choice", "printed") else "text"
        fields.append({"id": fid, "rect": [round(v, 2) for v in r], "kind": kind})
    ids = {f["id"] for f in fields}
    groups = [g for g in ([str(i) for i in g if str(i) in ids] for g in answer.get("groups") or []
                          if isinstance(g, list)) if len(set(g)) >= 2]
    return {"fields": fields, "groups": [list(dict.fromkeys(g)) for g in groups]}


def _png_b64(png: bytes) -> str:
    return base64.standard_b64encode(png).decode()


class Failed(Exception):
    """A page the service answered without a usable reply (a refusal, cut off, an error): logged, retried next run."""


# ---------------------------------------------------------------------------------------------------------- Claude
class Claude:
    kind, batch, chunk = "vlm", True, 100

    def __init__(self, model: str = "claude-opus-5"):
        self.model = model

    def params(self, png: bytes, meta: dict) -> dict:
        # no server-side fallbacks: an arm is one model's answers, so a refusal is a failed page, not another model's
        return {"model": self.model, "max_tokens": 64000,
                "output_config": {"format": {"type": "json_schema", "schema": schema()}},
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _png_b64(png)}},
                    {"type": "text", "text": PROMPT.format(w=meta["img_w"], h=meta["img_h"], box=BOX_PIXELS)}]}]}

    def call(self, png: bytes, meta: dict) -> dict:
        import anthropic
        with anthropic.Anthropic().messages.stream(**self.params(png, meta)) as st:
            return st.get_final_message().to_dict()

    def submit(self, items: list[tuple[str, bytes, dict]]) -> str:
        import anthropic
        reqs = [{"custom_id": cid, "params": self.params(png, meta)} for cid, png, meta in items]
        return anthropic.Anthropic().messages.batches.create(requests=reqs).id

    def poll(self, job: str) -> Optional[dict[str, dict]]:
        """None while the job runs; else {custom id: the reply, or {"error": ...}}."""
        import anthropic
        client = anthropic.Anthropic()
        if client.messages.batches.retrieve(job).processing_status != "ended":
            return None
        out = {}
        for r in client.messages.batches.results(job):
            out[r.custom_id] = r.result.message.to_dict() if r.result.type == "succeeded" else {"error": r.result.type}
        return out

    @staticmethod
    def answer(raw: dict) -> dict:
        if raw.get("stop_reason") != "end_turn":
            raise Failed(f"stop_reason {raw.get('stop_reason')}")
        return json.loads(next(b["text"] for b in raw["content"] if b["type"] == "text"))

    def translate(self, raw: dict, meta: dict) -> dict:
        return from_answer(self.answer(raw), meta)

    def cost(self, raw: dict, batch: bool) -> float:
        u, (pi, po) = raw.get("usage") or {}, PRICES.get(self.model, (0, 0))
        tok_in = (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) + \
            (u.get("cache_creation_input_tokens") or 0)
        return (tok_in * pi + (u.get("output_tokens") or 0) * po) / 1e6 * (BATCH_SHARE if batch else 1)


# ---------------------------------------------------------------------------------------------------------- Gemini
class Gemini:
    """Batches go inline (the SDK's own requests, 20 MB a job): 20 pages a job (a page image is up to ~0.6 MB as base64). The image at ultra-high resolution
    (Gemini counts an image's tokens by the setting, not its size, so the default would squeeze a dense page)."""
    kind, batch, chunk = "vlm", True, 20

    def __init__(self, model: str = "gemini-4-argon"):
        self.model = model

    def _client(self):
        """One client kept for the adapter's life: a client nothing holds is closed, mid-request, when collected."""
        with _LOCK:                   # pages go in threads: two clients made at once, one is dropped and closed
            if getattr(self, "_c", None) is None:
                from google import genai
                self._c = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        return self._c

    def request(self, png: bytes, meta: dict) -> dict:
        return {"contents": [{"role": "user", "parts": [
                    {"inline_data": {"data": png, "mime_type": "image/png"},
                     "media_resolution": {"level": "MEDIA_RESOLUTION_ULTRA_HIGH"}},
                    {"text": PROMPT.format(w=meta["img_w"], h=meta["img_h"], box=BOX_2D)}]}],
                # response_schema, not response_json_schema: the batch service ignored the JSON schema (2026-11-05)
                "config": {"response_mime_type": "application/json", "response_schema": gemini_schema(),
                           "max_output_tokens": 32768}}     # the batch service's ceiling

    def call(self, png: bytes, meta: dict) -> dict:
        r = self.request(png, meta)
        resp = self._client().models.generate_content(model=self.model, contents=r["contents"], config=r["config"])
        return resp.model_dump(mode="json", exclude_none=True)

    def submit(self, items: list[tuple[str, bytes, dict]]) -> str:
        src = [{**self.request(png, meta), "metadata": {"custom_id": cid}} for cid, png, meta in items]
        return self._client().batches.create(model=self.model, src=src).name

    def poll(self, job: str) -> Optional[dict[str, dict]]:
        j = self._client().batches.get(name=job)
        state = j.state.name if hasattr(j.state, "name") else str(j.state)
        if state in ("JOB_STATE_QUEUED", "JOB_STATE_PENDING", "JOB_STATE_RUNNING", "JOB_STATE_UPDATING",
                     "JOB_STATE_CANCELLING"):
            return None
        out = {}
        for r in (j.dest.inlined_responses if j.dest else None) or []:
            cid = (r.metadata or {}).get("custom_id")
            if cid:
                out[cid] = r.response.model_dump(mode="json", exclude_none=True) if r.response else \
                    {"error": str(r.error)}
        if not out:
            out["_job"] = {"error": state}
        return out

    @staticmethod
    def answer(raw: dict) -> dict:
        cands = raw.get("candidates") or []
        if not cands:
            raise Failed(f"no candidates ({(raw.get('prompt_feedback') or {}).get('block_reason')})")
        if cands[0].get("finish_reason") not in (None, "STOP"):
            raise Failed(f"finish_reason {cands[0].get('finish_reason')}")
        text = "".join(p.get("text", "") for p in (cands[0].get("content") or {}).get("parts") or []
                       if not p.get("thought"))
        return json.loads(text)

    def translate(self, raw: dict, meta: dict) -> dict:
        return from_answer(self.answer(raw), meta, box="box_2d")

    def cost(self, raw: dict, batch: bool) -> float:
        u, (pi, po) = raw.get("usage_metadata") or {}, PRICES.get(self.model, (0, 0))
        out = (u.get("candidates_token_count") or 0) + (u.get("thoughts_token_count") or 0)
        return ((u.get("prompt_token_count") or 0) * pi + out * po) / 1e6 * (BATCH_SHARE if batch else 1)


# ---------------------------------------------------------------------------------------------------------- OpenAI
class OpenAI:
    """The Responses API, the image at its "original" detail (the "high" detail downscales a page this size)."""
    kind, batch, chunk = "vlm", True, 100

    def __init__(self, model: str = "gpt-6.1-sol"):
        self.model = model

    def body(self, png: bytes, meta: dict) -> dict:
        return {"model": self.model,
                "input": [{"role": "user", "content": [
                    {"type": "input_image", "image_url": f"data:image/png;base64,{_png_b64(png)}", "detail": "original"},
                    {"type": "input_text", "text": PROMPT.format(w=meta["img_w"], h=meta["img_h"], box=BOX_PIXELS)}]}],
                "text": {"format": {"type": "json_schema", "name": "fields", "schema": schema(), "strict": True}}}

    def call(self, png: bytes, meta: dict) -> dict:
        import openai
        return openai.OpenAI().responses.create(**self.body(png, meta)).to_dict()

    def submit(self, items: list[tuple[str, bytes, dict]]) -> str:
        import io
        import openai
        client = openai.OpenAI()
        lines = "\n".join(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/responses",
                                      "body": self.body(png, meta)}) for cid, png, meta in items)
        f = client.files.create(file=("batch.jsonl", io.BytesIO(lines.encode())), purpose="batch")
        return client.batches.create(input_file_id=f.id, endpoint="/v1/responses", completion_window="24h").id

    def poll(self, job: str) -> Optional[dict[str, dict]]:
        import openai
        client = openai.OpenAI()
        b = client.batches.retrieve(job)
        if b.status in ("validating", "in_progress", "finalizing", "cancelling"):
            return None
        out = {}
        for fid in (b.output_file_id, b.error_file_id):
            for line in (client.files.content(fid).text.splitlines() if fid else []):
                r = json.loads(line)
                resp = r.get("response") or {}
                out[r["custom_id"]] = resp.get("body") if resp.get("status_code") == 200 else \
                    {"error": r.get("error") or resp.get("body")}
        if not out:
            out["_job"] = {"error": b.status}
        return out

    @staticmethod
    def answer(raw: dict) -> dict:
        if raw.get("status") != "completed":
            raise Failed(f"status {raw.get('status')}: {raw.get('incomplete_details')}")
        for item in raw.get("output") or []:
            for c in item.get("content") or [] if item.get("type") == "message" else []:
                if c.get("type") == "refusal":
                    raise Failed("refusal")
                if c.get("type") == "output_text":
                    return json.loads(c["text"])
        raise Failed("no output text")

    def translate(self, raw: dict, meta: dict) -> dict:
        return from_answer(self.answer(raw), meta)

    def cost(self, raw: dict, batch: bool) -> float:
        u, (pi, po) = raw.get("usage") or {}, PRICES.get(self.model, (0, 0))
        return ((u.get("input_tokens") or 0) * pi + (u.get("output_tokens") or 0) * po) / 1e6 * \
            (BATCH_SHARE if batch else 1)


# ----------------------------------------------------------------------------------------------------------- Azure
def _poly_rect(poly: list[float], scale: float, meta: dict) -> list[float]:
    xs, ys = poly[0::2], poly[1::2]
    return [round(v, 2) for v in (min(xs) * scale + meta["x0"], min(ys) * scale + meta["y0"],
                                  max(xs) * scale + meta["x0"], max(ys) * scale + meta["y0"])]


def _overlaps(a: list[float], b: list[float]) -> bool:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w > 0 and h > 0 and w * h >= 0.5 * small


class Azure:
    """prebuilt-layout with key-value pairs (an add-on at no charge), on the page's PDF. Its unchecked boxes
    (selection marks) are choice fields; the answer areas of its key-value pairs text fields, unless the area is a
    selection mark already counted. Empty table cells are not taken (they are in the saved reply, for a variant).
    Needs AZURE_DI_ENDPOINT and AZURE_DI_KEY in .env."""
    kind, batch, chunk = "doc", False, 1
    model = "azure-layout"

    def call_pdf(self, pdf: bytes) -> dict:
        from azure.ai.documentintelligence import DocumentIntelligenceClient
        from azure.ai.documentintelligence.models import DocumentAnalysisFeature
        from azure.core.credentials import AzureKeyCredential
        client = DocumentIntelligenceClient(os.environ["AZURE_DI_ENDPOINT"], AzureKeyCredential(os.environ["AZURE_DI_KEY"]))
        poller = client.begin_analyze_document("prebuilt-layout", pdf, features=[DocumentAnalysisFeature.KEY_VALUE_PAIRS],
                                               content_type="application/octet-stream")
        return poller.result().as_dict()

    @staticmethod
    def translate(raw: dict, meta: dict) -> dict:
        pages = raw.get("pages") or []
        if not pages:
            raise Failed("no pages")
        pg = pages[0]
        scale = meta["w"] / pg["width"]          # inches for a PDF, pixels for an image: either way to points
        fields = []
        for k, m in enumerate(pg.get("selectionMarks") or []):
            fields.append({"id": f"s{k}", "rect": _poly_rect(m["polygon"], scale, meta), "kind": "choice"})
        marks = [f["rect"] for f in fields]
        for k, kv in enumerate(raw.get("keyValuePairs") or []):
            for reg in ((kv.get("value") or {}).get("boundingRegions") or []):
                if reg.get("pageNumber", 1) != pg.get("pageNumber", 1):
                    continue
                r = _poly_rect(reg["polygon"], scale, meta)
                if not any(_overlaps(r, m) for m in marks):
                    fields.append({"id": f"v{k}", "rect": r, "kind": "text"})
        return {"fields": fields, "groups": []}

    def cost(self, raw: dict, batch: bool) -> float:
        return PER_PAGE[self.model]


class AzureCells(Azure):
    """Azure as above plus its empty table cells as text fields (those not over a selection mark): blank answer
    areas Azure gives no key-value pair for sit in its tables (2026-11-06, 20 pages: recall 31 -> 53). Read from
    azure-layout's saved replies; never sent (`derive` writes it)."""
    raw_arm, derive_only = "azure-layout", True

    @staticmethod
    def translate(raw: dict, meta: dict) -> dict:
        out = Azure.translate(raw, meta)
        pg = raw["pages"][0]
        scale, marks = meta["w"] / pg["width"], [f["rect"] for f in out["fields"] if f["kind"] == "choice"]
        for t, table in enumerate(raw.get("tables") or []):
            for k, cell in enumerate(table.get("cells") or []):
                regs = [r for r in cell.get("boundingRegions") or [] if r.get("pageNumber", 1) == pg.get("pageNumber", 1)]
                if (cell.get("content") or "").strip() or not regs:
                    continue
                r = _poly_rect(regs[0]["polygon"], scale, meta)
                if not any(_overlaps(r, m) for m in marks):
                    out["fields"].append({"id": f"t{t}c{k}", "rect": r, "kind": "text"})
        return out

    def cost(self, raw: dict, batch: bool) -> float:
        return 0.0


# -------------------------------------------------------------------------------------------------------- Textract
class Textract:
    """AnalyzeDocument with FORMS on the page's PDF (one page a call, sync). Its selection elements are choice
    fields; its VALUE blocks text fields, unless the value holds a selection element (counted as that). No
    SIGNATURES: it finds signed signatures, not signature lines. Uses the AWS login (region from its config)."""
    kind, batch, chunk = "doc", False, 1
    model = "textract-forms"

    def call_pdf(self, pdf: bytes) -> dict:
        import boto3
        raw = boto3.client("textract").analyze_document(Document={"Bytes": pdf}, FeatureTypes=["FORMS"])
        raw.pop("ResponseMetadata", None)
        return raw

    @staticmethod
    def translate(raw: dict, meta: dict) -> dict:
        blocks = raw.get("Blocks") or []
        by_id = {b["Id"]: b for b in blocks}

        def rect(b):
            bb = b["Geometry"]["BoundingBox"]
            return [round(v, 2) for v in (meta["x0"] + bb["Left"] * meta["w"], meta["y0"] + bb["Top"] * meta["h"],
                                          meta["x0"] + (bb["Left"] + bb["Width"]) * meta["w"],
                                          meta["y0"] + (bb["Top"] + bb["Height"]) * meta["h"])]
        fields = [{"id": f"s{k}", "rect": rect(b), "kind": "choice"}
                  for k, b in enumerate(b for b in blocks if b["BlockType"] == "SELECTION_ELEMENT")]
        for k, b in enumerate(blocks):
            if b["BlockType"] != "KEY_VALUE_SET" or "VALUE" not in (b.get("EntityTypes") or []):
                continue
            kids = [by_id[i] for rel in b.get("Relationships") or [] if rel["Type"] == "CHILD"
                    for i in rel["Ids"] if i in by_id]
            if any(c["BlockType"] == "SELECTION_ELEMENT" for c in kids):
                continue
            fields.append({"id": f"v{k}", "rect": rect(b), "kind": "text"})
        return {"fields": fields, "groups": []}

    def cost(self, raw: dict, batch: bool) -> float:
        return PER_PAGE[self.model]


def service(arm: str):
    """The service for an arm name: a model id for the VLMs, azure-layout (-cells), textract-forms."""
    if arm.startswith("claude-"):
        return Claude(arm)
    if arm.startswith("gemini-"):
        return Gemini(arm)
    if arm.startswith("gpt-"):
        return OpenAI(arm)
    if arm == "azure-layout":
        return Azure()
    if arm == "azure-layout-cells":
        return AzureCells()
    if arm == "textract-forms":
        return Textract()
    raise ValueError(f"unknown arm {arm}")
