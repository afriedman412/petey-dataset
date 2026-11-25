"""Read every form's title, author and host, and decide its publisher (petey/docs/PLAN_PUBLISHERS_2026-11-22.md).

    which=forms   every form with a blueprint (3,903 on 2026-11-22), through petey_dataset.publisher.record (the same
                  step the staging script and the key update run): runs/hand_review/form_about.json
    which=bulk    the unvalidated bulk pool (runs/training/v2/labels/wild.jsonl): text only (a picture when there is no
                  text layer), -> runs/publishers/bulk.json {form: {title, author, ..., pages, fields}}
    which=<file>  only the forms listed in a file (one id a line, or a JSON list)
    which=remerge the spelling-variant merges again on the saved record (petey_dataset.publisher.remerge): no model
                  calls, no key rebuild, sides unchanged; prints what changed and the merges skipped

The model's readings are cached by file (petey_dataset.publisher.READS), so a run that stops picks up where it left
off and a second run costs nothing.

    PYTHONPATH=. venv/bin/python scripts/publishers.py forms [--workers 8] [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import petey_dataset as D  # noqa: E402
from petey_dataset import publisher as P  # noqa: E402

OUT = D.RUNS / "publishers"
WILD = D.RUNS / "training" / "v2" / "labels" / "wild.jsonl"
ACQ = {"wg": D.RUNS / "acquisition" / "wild_gov", "wp": D.RUNS / "acquisition" / "wild_private"}


def load_env() -> None:
    import os
    env = Path.home() / ".config" / "petey" / ".env"
    if env.exists() and not os.environ.get("ANTHROPIC_API_KEY"):
        for ln in env.read_text().splitlines():
            if ln.startswith("ANTHROPIC_API_KEY="):
                os.environ["ANTHROPIC_API_KEY"] = ln.split("=", 1)[1].strip().strip("'\"")


def bulk_jobs() -> list[dict]:
    rec, files = {}, {}
    for tag, d in ACQ.items():
        for ln in (d / "fetched.jsonl").open():
            r = json.loads(ln)
            rec[f"wild__{tag}_{r['url_id']}"] = r
        files.update({p.name: p for p in (d / "pdf").rglob("*.pdf")})
    forms = {}
    for ln in WILD.open():
        r = json.loads(ln)
        f = forms.setdefault(r["form"], {"pages": 0, "fields": 0})
        f["pages"] += 1
        f["fields"] += len(r["boxes"])
    jobs = []
    for f, c in sorted(forms.items()):
        r = rec.get(f, {})
        host, how = P.host_publisher(r.get("url"), r.get("found_on"))
        jobs.append({"form": f, "pdf": files.get(r.get("file_name") or ""), "image": False, "host": host,
                     "host_how": how, "sha": r.get("sha256"), **c})
    return jobs


def run(jobs: list[dict], workers: int) -> dict[str, dict]:
    import anthropic
    client = anthropic.Anthropic(max_retries=6)
    out, todo = {}, []
    for j in jobs:
        if not j["pdf"]:
            out[j["form"]] = {**_row(j, None), "error": "no blank"}
        elif (hit := P.cached(j.get("sha") or P.file_sha(j["pdf"]), j["image"])):
            out[j["form"]] = _row(j, hit)
        else:
            todo.append(j)
    print(f"{len(jobs)} forms: {len(jobs) - len(todo)} already read, {len(todo)} to read", flush=True)
    t0, done, tok = time.time(), 0, [0, 0]

    def one(j):
        return j, P.read_form(j["pdf"], image=j["image"], client=client, sha=j.get("sha"))
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, j) for j in todo]
        for fu in as_completed(futs):
            try:
                j, r = fu.result()
                out[j["form"]] = _row(j, r)
                tok = [tok[0] + r["tokens"][0], tok[1] + r["tokens"][1]]
            except Exception as e:  # noqa: BLE001
                j = todo[futs.index(fu)]
                out[j["form"]] = {**_row(j, None), "error": f"{type(e).__name__}: {e}"[:300]}
            done += 1
            if done % 100 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"  {done}/{len(todo)} in {el / 60:.1f} min ({done / el * 60:.0f} a minute); tokens in "
                      f"{tok[0]:,} out {tok[1]:,}", flush=True)
    return out


def _row(j: dict, r: dict | None) -> dict:
    keep = {k: j[k] for k in ("pages", "fields") if k in j}
    d = P.decide(P.issuer_key(r) if r else None, j["host"])
    return {**{k: (r or {}).get(k) for k in P.READING}, "host": j["host"], "host_how": j["host_how"],
            "publisher": d["publisher"], "publisher_read": d["publisher"], "how": d["how"], **keep}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("which", help="forms | bulk | remerge | a file of form ids")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="bulk: read only the first N (a trial)")
    a = ap.parse_args(argv)
    if a.which == "remerge":
        changed, skipped = P.remerge()
        moves = collections.Counter(changed.values())
        print(f"-> {P.ABOUT}: {len(changed)} forms' publisher changed")
        for (old, new), n in sorted(moves.items(), key=lambda x: (-x[1], x[0])):
            print(f"  {n:>3}  {old} -> {new}")
        for k, o, sides in skipped:
            print(f"  skipped (would sit on {' and '.join(sides)}): {k} / {o}")
        return 0
    load_env()
    if a.which != "bulk":
        only = None
        if a.which != "forms":
            txt = Path(a.which).read_text()
            only = json.loads(txt) if txt.lstrip().startswith("[") else [x.strip() for x in txt.split() if x.strip()]
        got = P.record(only, workers=a.workers)
        c = collections.Counter(r["how"] for r in got.values())
        merged = P.merge_variants(P.about())
        print(f"-> {P.ABOUT}: {len(got)} forms {dict(c)}; no title {sum(not r['title'] for r in got.values())}; "
              f"{len(merged)} names merged (spelling variants, divisions)")
        return 0
    jobs = bulk_jobs()[:a.limit or None]
    got = run(jobs, a.workers)
    dest = OUT / "bulk.json"
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads(dest.read_text()) if dest.exists() else {}
    old.update(got)
    dest.write_text(json.dumps(dict(sorted(old.items())), indent=1, ensure_ascii=False))
    c = collections.Counter(r["how"] for r in got.values())
    print(f"-> {dest}: {dict(c)}; errors {sum('error' in r for r in got.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
