"""The one train / val / test split (petey/docs/PLAN_ONE_SPLIT_2026-11-18.md; the rules: docs/DATASET_RULES.md).

Every structure-checked form has one permanent side, and every page goes with its form. This module is the one place
that reads and grows the side file, `runs/benchmark/split.json` (tracked):

    {"version": 3, "made": "2026-11-22", "from": 2, "why": "...", "rule": "...",
     "forms": {form: {"side": "train" | "val" | "test", "group": ..., "assigned": "2026-11-22",
                      "how": "v2" | "scraped 2026-11-12 (...)" | "copy of <form> (...)" | "publisher <key>" | "balance",
                      "moved": {"from": side, "on": date, "why": ...}  (only on forms a re-split moved)}}}

Versioned (Andrew, 2026-11-22: "we should be versioning the splits"). Between versions the file only grows: new forms
get sides by rule and a form never changes side (`add` refuses). Moving forms is a re-split (`resplit`, Andrew's
call): the outgoing version is frozen as runs/benchmark/splits/v<N>.json (tracked, never edited again) and the file
becomes version N+1, each moved form marked with where it came from and why. Every key build records the version it
used. Version 2 is split v2 as it stood on 2026-11-22, the 2026-11-12 scraped additions included (`seed_from_v2`);
version 3 moved the forms of publishers on two sides to one (PLAN_PUBLISHERS_2026-11-22).

New forms get their side by rule (`assign`), automatically (Andrew, 2026-11-22: "I'm trusting you for sides! it's
the whole point of automating it"):

    1. a copy goes with its original: a page at the leakage tool's copy bars (SSCD whole page, wording) against a form
       that has a side takes that form's side and group; new forms that copy each other go together
    2. else its publisher's side: its recorded publisher (petey_dataset.publisher, the form's issuer), when a form of
       that publisher already has a side
    3. else balance: the side furthest below its 70 / 15 / 15 share of fields, publishers kept together, in a seeded
       order
"""
from __future__ import annotations

import collections
import json
import random
from pathlib import Path
from typing import Iterable, Optional

import petey_dataset as D

FILE = D.BENCHMARK / "split.json"
VERSIONS = D.BENCHMARK / "splits"                     # the frozen versions, v<N>.json
V2 = D.RUNS / "inventory" / "formats" / "v2" / "split.json"
V2_ADDITIONS = V2.parent / "split_additions_2026-11-12.json"
SIDES = ("train", "val", "test")
SHARE = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 20261122
SEED_HEAD = {"version": 2, "made": "2026-11-22", "from": None,
             "why": "split v2 (2026-11-06) with the 2026-11-12 scraped additions, as it stood on 2026-11-22"}
RULE = ("by form; every page with its form; a form never changes side. New forms: a copy takes its original's side "
        "and group; else its publisher's side; else the side furthest below its 70 / 15 / 15 share of fields "
        "(docs/DATASET_RULES.md)")


def load(path: Path = FILE) -> dict[str, dict]:
    """{form: {side, group, assigned, how[, moved]}}."""
    return json.loads(Path(path).read_text())["forms"]


def meta(path: Path = FILE) -> dict:
    """The file's version header: {"version", "made", "from", "why"}."""
    d = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    return {k: d.get(k) for k in ("version", "made", "from", "why")}


def sides(path: Path = FILE) -> dict[str, str]:
    """{form: side}."""
    return {f: r["side"] for f, r in load(path).items()}


def side(form: str, path: Path = FILE) -> Optional[str]:
    r = load(path).get(form)
    return r["side"] if r else None


def write(forms: dict[str, dict], path: Path = FILE, head: Optional[dict] = None) -> None:
    """Write the side file; its version header kept as it was unless `head` is given."""
    path = Path(path)
    head = head or meta(path) if path.exists() else head or SEED_HEAD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**head, "rule": RULE, "forms": dict(sorted(forms.items()))}, indent=1) + "\n")


def add(new: dict[str, dict], path: Path = FILE) -> dict[str, dict]:
    """Add assignments to the file. A form already in it keeps its side: asking for another one is an error. The forms
    as written."""
    forms = load(path)
    for f, r in new.items():
        if r.get("side") not in SIDES:
            raise ValueError(f"{f}: no such side {r.get('side')!r}")
        if f in forms and forms[f]["side"] != r["side"]:
            raise ValueError(f"{f} is on {forms[f]['side']}; a form never changes side")
    forms.update({f: r for f, r in new.items() if f not in forms})
    write(forms, path)
    return forms


def resplit(moves: dict[str, tuple[str, str]], why: str, today: str, path: Path = FILE,
            versions: Path = VERSIONS) -> dict:
    """Move forms to other sides as a new version: {form: (new side, why)}. The current file is frozen as
    versions/v<N>.json first; the file becomes version N+1, each moved form marked {"moved": {"from", "on", "why"}}.
    Returns the new header. Moving forms is Andrew's call; nothing else moves a form."""
    path, versions = Path(path), Path(versions)
    forms, head = load(path), meta(path)
    n = head.get("version") or 1
    frozen = versions / f"v{n}.json"
    if frozen.exists():
        raise ValueError(f"{frozen} exists: version {n} is already frozen")
    for f, (s, _w) in moves.items():
        if f not in forms:
            raise ValueError(f"{f} has no side to move from")
        if s not in SIDES:
            raise ValueError(f"{f}: no such side {s!r}")
    versions.mkdir(parents=True, exist_ok=True)
    frozen.write_text(path.read_text())
    for f, (s, w) in moves.items():
        if forms[f]["side"] != s:
            forms[f] = {**forms[f], "side": s, "moved": {"from": forms[f]["side"], "on": today, "why": w}}
    new_head = {"version": n + 1, "made": today, "from": n, "why": why}
    write(forms, path, new_head)
    return new_head


def seed_from_v2(v2: Path = V2, additions: Path = V2_ADDITIONS) -> dict[str, dict]:
    """The side file's starting content: split v2's sides and groups as they stand, the 2026-11-12 scraped additions
    marked as such."""
    S = json.loads(Path(v2).read_text())
    add_ = json.loads(Path(additions).read_text()) if Path(additions).exists() else {}
    made = S.get("made", "2026-11-06")
    out = {}
    for f, s in S["split"].items():
        a = add_.get(f)
        out[f] = {"side": s, "group": S.get("group", {}).get(f), "assigned": "2026-11-12" if a else made,
                  "how": f"scraped 2026-11-12 ({a['how']})" if a else "v2"}
    return out


# ---- assigning new forms ----

def _clusters(forms: list[str], pairs: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Forms joined by `pairs` (union-find), each cluster sorted, clusters in order of their first form."""
    parent = {f: f for f in forms}

    def find(f):
        while parent[f] != f:
            parent[f] = parent[parent[f]]
            f = parent[f]
        return f
    for a, b in pairs:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    out = collections.defaultdict(list)
    for f in forms:
        out[find(f)].append(f)
    return sorted((sorted(c) for c in out.values()), key=lambda c: c[0])


def assign(new: list[str], known: dict[str, dict], *, copies: dict[str, tuple[str, float, str]] = None,
           new_pairs: Iterable[tuple[str, str]] = (), publisher_of: dict[str, str] = None,
           fields: dict[str, int] = None, today: str, seed: int = SEED) -> dict[str, dict]:
    """Sides for the forms in `new` (none of them in `known`, the side file's forms).

    copies     {new form: (assigned form it copies, score, why)}: its best copy among forms that have a side
    new_pairs  (new form, new form) pairs that copy each other: they go together
    publisher_of {form: recorded publisher key} (petey_dataset.publisher), for new and assigned forms
    fields     {form: field count}, for new and assigned forms (the balance)

    {form: {side, group, assigned, how}}, in the side file's shape."""
    copies, publisher_of, fields = copies or {}, publisher_of or {}, fields or {}
    new = sorted(set(new) - set(known))
    tot = collections.Counter()
    for f, r in known.items():
        tot[r["side"]] += fields.get(f, 0)
    pub_side = collections.defaultdict(collections.Counter)    # publisher -> {side: forms}, from the assigned forms
    pub_group = {}
    for f, r in known.items():
        p = publisher_of.get(f)
        if p:
            pub_side[p][r["side"]] += 1
            pub_group.setdefault((p, r["side"]), r.get("group"))

    def publisher(p: Optional[str]) -> Optional[tuple[str, str, Optional[str]]]:
        if not p or p not in pub_side:
            return None
        s, _n = max(pub_side[p].items(), key=lambda kv: (kv[1], kv[0] == "train", kv[0]))
        return s, p, pub_group.get((p, s))

    out: dict[str, dict] = {}
    rest = []
    for c in _clusters(new, new_pairs):
        hit = sorted((-copies[f][1], copies[f][0], copies[f][2], f) for f in c if f in copies and copies[f][0] in known)
        if hit:
            _s, orig, why, f0 = hit[0]
            for f in c:
                how = f"copy of {orig} ({why})" if f == f0 else f"copies {f0}, a copy of {orig}"
                out[f] = {"side": known[orig]["side"], "group": known[orig].get("group"), "how": how}
            continue
        pub = next((p for f in c if (p := publisher(publisher_of.get(f)))), None)
        if pub:
            s, k, g = pub
            for f in c:
                out[f] = {"side": s, "group": g or f"publisher:{k}", "how": f"publisher {k}"}
            continue
        rest.append(c)
    # balance: clusters of one (unassigned) publisher go together, a seeded order, each to the side furthest below
    # its share
    sites: dict[str, list[str]] = {}
    for c in rest:
        p = next((publisher_of[f] for f in c if publisher_of.get(f)), "")
        sites.setdefault(p or f"form:{c[0]}", []).extend(c)
    tot.update({out[f]["side"]: fields.get(f, 0) for f in out})
    order = sorted(sites)
    random.Random(seed).shuffle(order)
    for k in order:
        total = sum(tot.values()) or 1
        s = min(SIDES, key=lambda x: (tot[x] / total - SHARE[x], x))
        for f in sites[k]:
            out[f] = {"side": s, "group": k if k.startswith("form:") else f"publisher:{k}", "how": "balance"}
            tot[s] += fields.get(f, 0)
    return {f: {**r, "assigned": today} for f, r in sorted(out.items())}
