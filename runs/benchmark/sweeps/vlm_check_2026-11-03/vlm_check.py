"""Ask a VLM whether each box of the key sweep (key_sweep_2026-11-03.md: boxes the light path AND FFDNet drew where
the benchmark key has nothing) is really a field (Andrew, 2026-11-03: "the vast vast majority of these are not correct
fields"; "let's run them through a VLM"). Boxes that now sit on a key field (added since) are skipped.

Each box goes as a crop of its page: the box in red, the key's fields in thin blue. Claude Opus 5 at low effort,
structured output; server-side refusal fallback on.

    PYTHONPATH=. venv/bin/python runs/benchmark/sweeps/vlm_check_2026-11-03/vlm_check.py [N]   (N: a pilot of N boxes)
"""
import base64
import collections
import concurrent.futures as cf
import json
import random
import sys
from pathlib import Path

import anthropic
import pymupdf
from dotenv import load_dotenv

HERE = Path(__file__).parent
ROOT = HERE.parents[3]
KEY = ROOT / "runs" / "benchmark" / "key"
load_dotenv(ROOT / ".env")
MODEL = "claude-opus-5"
PRICE_IN, PRICE_OUT = 5.0, 25.0                         # $ per million tokens

PROMPT = """This is part of one page of a form. A box is outlined in RED. Thin BLUE outlines are the places already \
recorded as fields on this form.

A field is a place on the page where the person filling in the form writes, types, ticks or signs an answer: a blank \
line or box for a value, a checkbox, a signature or date line, an office-use entry, one value's row of character \
boxes. Printed things are not fields: captions and labels, line numbers and item numbers (even when printed inside a \
box or circle), headings, table header cells, instructions, decorative or section rules, shading, and printed \
values (amounts, codes, "0", ".00").

Is the RED box a field that is NOT already covered by a blue outline? Answer "field" only if a person would really \
write, tick or sign something in that exact spot and no blue box already holds that answer. If the red box is a \
part of, or a second copy of, an answer a blue box already holds, it is not a new field. Use "unsure" only when the \
page truly does not show."""

WHY = ["new field", "printed label or number", "caption or text line", "table header", "rule or decoration",
       "already covered by a blue field", "part of a larger answer area", "shaded or not to be filled", "other"]
SCHEMA = {"type": "object",
          "properties": {"verdict": {"type": "string", "enum": ["field", "not a field", "unsure"]},
                         "why": {"type": "string", "enum": WHY},
                         "note": {"type": "string"}},
          "required": ["verdict", "why", "note"], "additionalProperties": False}

area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])  # noqa: E731
inter = lambda a, b: area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])  # noqa: E731


def crop(o: dict) -> bytes:
    p = pymupdf.open(KEY / "pages" / f"{o['page']}.pdf")[0]
    r = pymupdf.Rect(o["rect"])
    clip = pymupdf.Rect(r.x0 - 170, r.y0 - 90, r.x1 + 170, r.y1 + 90) & p.rect
    kf = KEY / f"{o['page']}.json"
    for k in (json.load(open(kf))["fields"] if kf.exists() else []):
        kr = pymupdf.Rect(k["rect"])
        if kr.intersects(clip):
            p.draw_rect(kr, color=(0, 0.45, 1), width=0.5)
    p.draw_rect(r + (-1, -1, 1, 1), color=(1, 0, 0), width=1.4)
    zoom = min(3.0, 1400 / max(clip.width, clip.height))
    return p.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip).tobytes("png")


def ask(client: anthropic.Anthropic, o: dict) -> dict:
    img = base64.standard_b64encode(crop(o)).decode()
    r = client.beta.messages.create(
        model=MODEL, max_tokens=4000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}},
            {"type": "text", "text": PROMPT}]}])
    u = r.usage
    if r.stop_reason == "refusal":
        return {"verdict": "unsure", "why": "other", "note": "refused", "tin": u.input_tokens, "tout": u.output_tokens}
    text = next(b.text for b in r.content if b.type == "text")
    return {**json.loads(text), "tin": u.input_tokens, "tout": u.output_tokens}


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    boxes = json.load(open(HERE / "boxes.json"))
    todo, gone = [], 0
    for o in boxes:
        kf = KEY / f"{o['page']}.json"
        if not (KEY / "pages" / f"{o['page']}.pdf").exists():
            gone += 1
            continue
        K = json.load(open(kf))["fields"] if kf.exists() else []
        if any(inter(o["rect"], k["rect"]) > 0.2 * min(area(o["rect"]), area(k["rect"])) for k in K):
            gone += 1                                     # a field was drawn there since the sweep
            continue
        todo.append(o)
    out_f = HERE / ("pilot.json" if n else "results.json")
    done = {(d["page"], tuple(d["rect"])): d for d in (json.load(open(out_f)) if out_f.exists() else [])}
    if n:
        random.seed(3)
        todo = random.sample(todo, min(n, len(todo)))
    todo = [o for o in todo if (o["page"], tuple(o["rect"])) not in done]
    print(f"{len(boxes)} swept, {gone} now on a key field or page gone, {len(todo)} to ask", flush=True)
    client = anthropic.Anthropic(max_retries=4)
    res = list(done.values())
    with cf.ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(ask, client, o): o for o in todo}
        for i, f in enumerate(cf.as_completed(futs), 1):
            o = futs[f]
            try:
                res.append({**o, **f.result()})
            except anthropic.APIError as e:
                res.append({**o, "verdict": "error", "why": "other", "note": str(e)[:200], "tin": 0, "tout": 0})
            if i % 50 == 0:
                json.dump(res, open(out_f, "w"), indent=1)
                print(i, flush=True)
    json.dump(res, open(out_f, "w"), indent=1)
    tin, tout = sum(r.get("tin", 0) for r in res), sum(r.get("tout", 0) for r in res)
    print(dict(collections.Counter(r["verdict"] for r in res)), dict(collections.Counter(r["why"] for r in res)))
    print(f"tokens in {tin} out {tout}: ${tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT:.2f} "
          f"(${(tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT) / max(1, len(res)):.4f} a box)")


if __name__ == "__main__":
    main()
