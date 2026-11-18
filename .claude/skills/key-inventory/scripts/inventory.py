"""The key-inventory skill: how much validated work is outside the benchmark key and the tuning set, without touching
either. Builds both sets into a temporary folder (with a copy of the page pick, so runs/benchmark/picks.json is not
written) and compares them with runs/benchmark/key and runs/benchmark/dev_key: forms and pages a rebuild would bring
in (fields, option groups, split values, by set and by split side), groups and fields added or removed on pages
already in, and what the build left out (forms with no structure check, not reviewed, ignored).

    venv/bin/python .claude/skills/key-inventory/scripts/inventory.py            (from the petey-dataset root)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BENCH = ROOT / "runs" / "benchmark"
SPLIT = ROOT / "runs" / "inventory" / "formats" / "v2" / "split.json"


def load(d: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in d.glob("*__p*.json")} if d.exists() else {}


def form_of(pid: str) -> str:
    return pid.rsplit("__p", 1)[0]


def group_kind(page: dict, g: list) -> str:
    """An option group (all its boxes choices) or a split value (text)."""
    kinds = {f["id"]: f["kind"] for f in page["fields"]}
    return "choice" if all(kinds.get(i) == "choice" for i in g) else "text"


def compare(old: dict[str, dict], new: dict[str, dict], sides: dict[str, str]) -> dict:
    """What `new` (a fresh build) has that `old` (the live set) does not, and what changed on the pages in both."""
    add = sorted(set(new) - set(old))
    known = {form_of(p) for p in old}
    forms = sorted({form_of(p) for p in add} - known)
    c = collections.Counter()
    for p in add:
        c["fields"] += len(new[p]["fields"])
        for g in new[p]["groups"]:
            c[group_kind(new[p], g)] += 1
    changed = []
    for p in sorted(set(new) & set(old)):
        o, n = old[p], new[p]
        og, ng = {tuple(sorted(g)) for g in o["groups"]}, {tuple(sorted(g)) for g in n["groups"]}
        df = len(n["fields"]) - len(o["fields"])
        if og != ng or df:
            changed.append(p)
        for g in ng - og:
            c["+" + group_kind(n, list(g))] += 1
        for g in og - ng:
            c["-" + group_kind(o, list(g))] += 1
        c["fields delta"] += df
    return {"pages": add, "forms": forms, "dropped": sorted(set(old) - set(new)), "changed": changed, "counts": c,
            "sets": collections.Counter(new[p]["set"] for p in add),
            "sides": collections.Counter(sides.get(f, "no side yet") for f in forms)}


def build(out: Path, picks: Path, spare: bool) -> str:
    cmd = [sys.executable, "eval/benchmark_key.py", "--out", str(out), "--picks", str(picks)] + (["--spare"] if spare else [])
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "."})
    if r.returncode:
        raise SystemExit(f"the key build failed:\n{r.stderr[-2000:]}")
    return r.stdout


def left_out(log: str) -> dict:
    """The build's "left out:" and "picked and kept:" counts."""
    out = {}
    for tag in ("left out:", "picked and kept:"):
        m = re.search(re.escape(tag) + r"\s*(\{.*\})", log)
        if m:
            out[tag.rstrip(":")] = json.loads(m.group(1).replace("'", '"'))
    return out


def report(name: str, live: int, d: dict) -> list[str]:
    c = d["counts"]
    sets = ", ".join(f"{s} {n}" for s, n in d["sets"].most_common())
    sides = ", ".join(f"{s} {n}" for s, n in sorted(d["sides"].items()))
    return [f"{name}: {live} pages now, {live + len(d['pages']) - len(d['dropped'])} after a rebuild",
            f"  new forms {len(d['forms'])}, new pages {len(d['pages'])} ({sets or 'none'}), {c['fields']} fields, "
            f"{c['choice']} option groups, {c['text']} split values",
            *( [f"  new forms by split side: {sides}"] if d["forms"] else [] ),
            f"  pages already in that changed: {len(d['changed'])}; option groups +{c['+choice']} / -{c['-choice']}, "
            f"split values +{c['+text']} / -{c['-text']}, fields {c['fields delta']:+d}",
            *( [f"  pages a rebuild drops: {len(d['dropped'])} ({', '.join(d['dropped'][:8])})"] if d["dropped"] else [] )]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", action="store_true", help="also print the comparison as JSON (new forms listed)")
    args = ap.parse_args(argv)
    sides = json.loads(SPLIT.read_text())["split"] if SPLIT.exists() else {}
    tmp = Path(tempfile.mkdtemp(prefix="key_inventory_"))
    try:
        shutil.copy(BENCH / "picks.json", tmp / "picks.json")
        log_key = build(tmp / "key", tmp / "picks.json", spare=False)
        build(tmp / "dev_key", tmp / "picks.json", spare=True)
        res = {name: compare(load(BENCH / live), load(tmp / live), sides)
               for name, live in (("benchmark key", "key"), ("tuning set", "dev_key"))}
        lines = []
        for name, live in (("benchmark key", "key"), ("tuning set", "dev_key")):
            lines += report(name, len(load(BENCH / live)), res[name])
        lo = left_out(log_key)
        skipped, kept = lo.get("left out", {}), lo.get("picked and kept", {})
        lines.append(f"waiting outside the key: {skipped.get('no structure check', 0)} forms validated by name with no "
                     f"structure check; {skipped.get('not reviewed', 0)} not reviewed; {skipped.get('form ignored', 0)} "
                     f"forms ignored")
        if kept:
            lines.append("picked forms kept anyway: " + ", ".join(f"{k} {n}" for k, n in kept.items()))
        print("\n".join(lines))
        if args.json:
            print(json.dumps({k: {**v, "counts": dict(v["counts"]), "sets": dict(v["sets"]), "sides": dict(v["sides"])}
                              for k, v in res.items()} | {"left out": skipped, "picked and kept": kept}, indent=1))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
