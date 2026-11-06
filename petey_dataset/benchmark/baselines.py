"""Outside methods on the flat-structure benchmark's pages (Andrew, 2026-11-05), one arm each: a VLM by its model id
(claude-opus-5, gemini-4-argon, gpt-6.1-sol, ...), azure-layout, textract-forms. The services and their
translations are in services.py (the entry point is eval/benchmark_baselines.py).

Every reply is saved as it came (runs/benchmark/baseline_raw/<arm>/<page id>.json, with the page's size and the
image's), then translated into runs/benchmark/predictions/<arm>/<page id>.json for benchmark_score. A page with a
saved reply is never sent again: a rerun after a key rebuild sends the new pages only, and `derive` rewrites the
predictions from the saved replies at no cost (after a change to a translation). A reply that cannot be used (a
refusal, cut off, not JSON) goes to <arm>/_failed/ and the page is sent again next run. One line a page (cost,
seconds, fields, error) to runs/benchmark/predictions/baselines_log.jsonl.

The VLMs go as batch jobs by default (half price, done within a day; `collect` fetches what has finished, and can
be run any time); `--now` sends the pages one by one instead. Azure and Textract are always one page a call. A run
whose estimate is over $2 stops unless `--yes`.

    PYTHONPATH=. venv/bin/python eval/benchmark_baselines.py run ARM [--limit N] [--page ID ...] [--now] [--yes]
    PYTHONPATH=. venv/bin/python eval/benchmark_baselines.py collect [ARM]
    PYTHONPATH=. venv/bin/python eval/benchmark_baselines.py derive ARM
    PYTHONPATH=. venv/bin/python eval/benchmark_baselines.py status
    PYTHONPATH=. venv/bin/python eval/benchmark_score.py runs/benchmark/predictions/ARM

`--key` / `--out` / `--raw`: another key in the same shape (the tuning set: runs/benchmark/dev_key into
runs/benchmark/dev_predictions and runs/benchmark/dev_baseline_raw)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path
from typing import Optional

import petey_dataset as D
from petey_dataset.benchmark import services as S

KEY = D.KEY
OUT = D.BENCHMARK / "predictions"
RAW = D.BENCHMARK / "baseline_raw"

LONG = 2048            # the page image's long edge in pixels, for every VLM (a letter page 1583 x 2048)
EST_IN, EST_OUT = 4500, 6000      # a page's tokens for the estimate: image + prompt in; answer + thinking out
CAP = 2.0              # $: a run estimated above this stops without --yes


def load_env() -> None:
    from dotenv import load_dotenv
    load_dotenv(D.ROOT / ".env")      # one file for the three repos (~/.config/petey/.env)


def page_meta(pdf: Path, png: bool) -> tuple[Optional[bytes], dict]:
    """The page image (VLMs) and its meta: the page's origin and size in points, the image's size in pixels."""
    import pymupdf
    with pymupdf.open(pdf) as doc:
        page = doc[0]
        r = page.rect
        meta = {"x0": r.x0, "y0": r.y0, "w": r.width, "h": r.height}
        if not png:
            return None, meta
        s = LONG / max(r.width, r.height)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(s, s))
        return pix.tobytes("png"), {**meta, "img_w": pix.width, "img_h": pix.height}


class Arm:
    def __init__(self, arm: str, key: Path = KEY, out: Path = OUT, raw: Path = RAW):
        self.arm, self.svc, self.key = arm, S.service(arm), key
        # an arm read from another's replies (azure-layout-cells) has their folder and is only derived, never sent
        self.pred, self.raw, self.log = out / arm, raw / getattr(self.svc, "raw_arm", arm), out / "baselines_log.jsonl"
        self.jobs_file = self.raw / "_jobs.json"

    # ---- state on disk
    def jobs(self) -> dict:
        return json.loads(self.jobs_file.read_text()) if self.jobs_file.exists() else {}

    def _save_jobs(self, jobs: dict) -> None:
        self.raw.mkdir(parents=True, exist_ok=True)
        self.jobs_file.write_text(json.dumps(jobs, indent=1))

    def pending(self) -> set[str]:
        return {pid for j in self.jobs().values() for pid in j["pages"].values()}

    def done(self) -> set[str]:
        return {p.stem for p in self.raw.glob("*.json") if not p.name.startswith("_")}

    def todo(self, pages: list[str]) -> list[str]:
        skip = self.done() | self.pending()
        return [p for p in pages if p not in skip]

    def _log(self, **row) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a") as f:
            f.write(json.dumps({"arm": self.arm, **row}) + "\n")

    def keep(self, pid: str, reply: dict, meta: dict, mode: str, seconds: Optional[float] = None) -> Optional[dict]:
        """Save a reply and its prediction (or put it with the failed ones); the prediction, or None."""
        batch = mode == "batch"
        rec = {"page_id": pid, "arm": self.arm, "mode": mode, "meta": meta, "reply": reply,
               **({"prompt": S.PROMPT_VERSION} if self.svc.kind == "vlm" else {})}
        no_reply = set(reply) == {"error"}        # the service gave an error, not a reply: nothing billed
        try:
            if no_reply:
                raise S.Failed(str(reply["error"]))
            pred = self.svc.translate(reply, meta)
        except (S.Failed, ValueError, KeyError, StopIteration, TypeError, AttributeError) as e:
            (self.raw / "_failed").mkdir(parents=True, exist_ok=True)
            (self.raw / "_failed" / f"{pid}.json").write_text(json.dumps(rec))
            self._log(page_id=pid, mode=mode, cost=0 if no_reply else round(self.svc.cost(reply, batch), 5),
                      seconds=seconds, error=f"{type(e).__name__}: {e}"[:300])
            return None
        self.raw.mkdir(parents=True, exist_ok=True)
        (self.raw / f"{pid}.json").write_text(json.dumps(rec))
        (self.raw / "_failed" / f"{pid}.json").unlink(missing_ok=True)
        self.pred.mkdir(parents=True, exist_ok=True)
        (self.pred / f"{pid}.json").write_text(json.dumps(pred))
        self._log(page_id=pid, mode=mode, cost=round(self.svc.cost(reply, batch), 5), seconds=seconds,
                  fields=len(pred["fields"]), groups=len(pred["groups"]))
        return pred

    # ---- actions
    def estimate(self, n: int, batch: bool) -> float:
        if self.svc.kind == "doc":
            return n * S.PER_PAGE[self.svc.model]
        pi, po = S.PRICES.get(self.arm, (0, 0))
        return n * (EST_IN * pi + EST_OUT * po) / 1e6 * (S.BATCH_SHARE if batch else 1)

    def one(self, pid: str) -> str:
        pdf = self.key / "pages" / f"{pid}.pdf"
        png, meta = page_meta(pdf, self.svc.kind == "vlm")
        t0 = time.time()
        try:
            reply = self.svc.call(png, meta) if self.svc.kind == "vlm" else self.svc.call_pdf(pdf.read_bytes())
        except Exception as e:      # noqa: BLE001 - any service error: logged, the page is sent again next run
            self._log(page_id=pid, mode="now", cost=0, seconds=round(time.time() - t0, 1),
                      error=f"{type(e).__name__}: {e}"[:300])
            return f"{pid}: {type(e).__name__}: {str(e)[:120]}"
        pred = self.keep(pid, reply, meta, "now", round(time.time() - t0, 1))
        return f"{pid}: {len(pred['fields'])} fields, {len(pred['groups'])} groups" if pred else f"{pid}: failed"

    def run(self, pages: list[str], now: bool = False, yes: bool = False, procs: int = 4) -> int:
        if getattr(self.svc, "derive_only", False):
            print(f"{self.arm} is read from {self.svc.raw_arm}'s replies: derive it, nothing is sent")
            return 1
        todo = self.todo(pages)
        batch = self.svc.batch and not now
        est = self.estimate(len(todo), batch)
        print(f"{self.arm}: {len(todo)} pages to send ({'batch' if batch else 'one by one'}), about ${est:.2f}")
        if not todo:
            return 0
        if est > CAP and not yes:
            print(f"over ${CAP:.0f}: not sent (--yes to send)")
            return 1
        if not batch:
            with cf.ThreadPoolExecutor(procs) as ex:
                for line in ex.map(self.one, todo):
                    print(" ", line, flush=True)
            return 0
        jobs = self.jobs()
        for at in range(0, len(todo), self.svc.chunk):
            chunk, items, ids = todo[at:at + self.svc.chunk], [], {}
            for k, pid in enumerate(chunk):
                png, meta = page_meta(self.key / "pages" / f"{pid}.pdf", True)
                cid = f"p{at + k}"
                items.append((cid, png, meta))
                ids[cid] = pid
            job = self.svc.submit(items)
            jobs[job] = {"pages": ids, "metas": {ids[c]: m for c, _, m in items}, "submitted": time.time()}
            self._save_jobs(jobs)
            print(f"  job {job}: {len(chunk)} pages")
        return 0

    def collect(self) -> tuple[int, int]:
        """Fetch the finished jobs: (pages kept, jobs still running)."""
        jobs, kept, running = self.jobs(), 0, 0
        for job, j in list(jobs.items()):
            res = self.svc.poll(job)
            if res is None:
                running += 1
                continue
            for cid, pid in j["pages"].items():
                reply = res.get(cid) or {"error": (res.get("_job") or {}).get("error", "no result")}
                kept += self.keep(pid, reply, j["metas"][pid], "batch") is not None
            del jobs[job]
            self._save_jobs(jobs)
        return kept, running

    def derive(self) -> int:
        """Rewrite the predictions from the saved replies (no calls); the pages that failed to translate."""
        bad = 0
        for p in sorted(self.raw.glob("*.json")):
            if p.name.startswith("_"):
                continue
            rec = json.loads(p.read_text())
            try:
                pred = self.svc.translate(rec["reply"], rec["meta"])
            except (S.Failed, ValueError, KeyError, StopIteration, TypeError, AttributeError) as e:
                print(f"  {p.stem}: {type(e).__name__}: {e}")
                bad += 1
                continue
            self.pred.mkdir(parents=True, exist_ok=True)
            (self.pred / f"{p.stem}.json").write_text(json.dumps(pred))
        return bad


def key_pages(key: Path) -> list[str]:
    return [x["page_id"] for x in json.loads((key / "index.json").read_text())]


def status(key: Path = KEY, out: Path = OUT, raw: Path = RAW) -> list[str]:
    pages = set(key_pages(key))
    cost: dict[str, float] = {}
    log = out / "baselines_log.jsonl"
    for line in (log.read_text().splitlines() if log.exists() else []):
        r = json.loads(line)
        cost[r["arm"]] = cost.get(r["arm"], 0.0) + (r.get("cost") or 0)
    rows = []
    for d in sorted(p for p in raw.glob("*") if p.is_dir()) if raw.exists() else []:
        a = Arm(d.name, key, out, raw)
        failed = len(list((d / "_failed").glob("*.json"))) if (d / "_failed").exists() else 0
        rows.append(f"{d.name:18} {len(a.done() & pages):5} of {len(pages)} key pages, {len(a.pending()):4} in jobs, "
                    f"{failed:3} failed, ${cost.get(d.name, 0):.2f} spent")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=("run", "collect", "derive", "status"))
    ap.add_argument("arm", nargs="?")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--page", action="append", default=[])
    ap.add_argument("--now", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--key", type=Path, default=KEY)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--raw", type=Path, default=RAW)
    args = ap.parse_args()
    if args.action == "status":
        print("\n".join(status(args.key, args.out, args.raw)) or "no arms yet")
        return 0
    load_env()
    if args.action == "collect":
        arms = [args.arm] if args.arm else [d.name for d in args.raw.glob("*") if (d / "_jobs.json").exists()]
        for name in arms:
            kept, running = Arm(name, args.key, args.out, args.raw).collect()
            print(f"{name}: {kept} pages kept, {running} jobs still running")
        return 0
    if not args.arm:
        ap.error("an arm is needed")
    arm = Arm(args.arm, args.key, args.out, args.raw)
    if args.action == "derive":
        bad = arm.derive()
        print(f"{args.arm}: predictions rewritten, {bad} replies not usable")
        return 0
    pages = args.page or key_pages(args.key)
    if args.limit:
        pages = arm.todo(pages)[:args.limit]
    return arm.run(pages, now=args.now, yes=args.yes, procs=args.procs)


if __name__ == "__main__":
    sys.exit(main())
