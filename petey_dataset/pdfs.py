"""The PDFs a dataset build reads, pinned by checksum (petey/docs/PLAN_DATASET_BUILD_2026-11-22.md, step 1).

The PDFs live in the blanks bucket, not in git; git holds a checksum list per area, so a commit pins the exact bytes
a build reads. The bucket is versioned: an entry's version id fetches those bytes even after the path is overwritten.

    area           local folder                          in the bucket
    source_pdfs    source_pdfs/                          source_pdfs/<path>        the blanks (scripts/push_blanks.sh)
    wild_gov       runs/acquisition/wild_gov/pdf/        bulk_pdfs/wild_gov/<path>     the bulk scraped forms
    wild_private   runs/acquisition/wild_private/pdf/    bulk_pdfs/wild_private/<path>

registry/pdfs/<area>.json: {"area", "bucket", "prefix", "made", "files": {path: [sha256, bytes, version id]}} and,
for the bulk areas, "forms": {url id: {"file": path, "site", "sector"}} (the scrape's kept rows, from its
fetched.jsonl, which stays out of git). scripts/pdf_manifest.py writes them after an upload; the per-agency lists in
registry/sources/ keep the source URLs and are not read here.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Optional

import petey_dataset as D

BUCKET = os.environ.get("PETEY_BLANKS_BUCKET", "petey-source-pdfs-2026")
REGISTRY = D.ROOT / "registry" / "pdfs"
ACQ = D.RUNS / "acquisition"
AREAS = {"source_pdfs": (D.SOURCE_PDFS, "source_pdfs"),
         "wild_gov": (ACQ / "wild_gov" / "pdf", "bulk_pdfs/wild_gov"),
         "wild_private": (ACQ / "wild_private" / "pdf", "bulk_pdfs/wild_private")}
SKIP_NAMES = {".DS_Store", "_manifest.json"}
SKIP_DIRS = {"_inbox"}                                 # source_pdfs/_inbox: a local drop folder, never pushed


class Mismatch(Exception):
    """A file's bytes are not the ones the checksum list names."""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def path(area: str) -> Path:
    return REGISTRY / f"{area}.json"


def load(area: str, registry: Path = None) -> dict:
    f = (Path(registry) / f"{area}.json") if registry else path(area)
    return json.loads(f.read_text())


def local_files(root: Path) -> dict[str, Path]:
    """{path under root: file} of what the area holds locally (links that point nowhere left out)."""
    out = {}
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root)
        if f.name in SKIP_NAMES or (rel.parts and rel.parts[0] in SKIP_DIRS) or not f.is_file():
            continue
        out[rel.as_posix()] = f
    return out


def resolve(src: str, files: dict) -> str:
    """A blueprint's `source_pdf` -> its path in the list: the path itself, else the one file of that name. Raises
    KeyError when none or several match (the build must not pick one by folder order)."""
    src = str(src)
    if src in files:
        return src
    name = PurePosixPath(src).name
    hits = [p for p in files if PurePosixPath(p).name == name]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"{src}: {'no file' if not hits else f'{len(hits)} files'} of that name in the list"
                   + (f" ({', '.join(sorted(hits)[:4])})" if hits else ""))


def check(p: Path, entry: list) -> None:
    """Raise Mismatch unless the file at p has the entry's bytes."""
    want, size = entry[0], entry[1]
    if not p.is_file():
        raise Mismatch(f"{p}: missing")
    if p.stat().st_size != size or sha256(p) != want:
        raise Mismatch(f"{p}: not the bytes the checksum list names ({want[:12]})")


# ---- the bucket ----

def _client():
    import boto3
    return boto3.client("s3")


def listing(prefix: str, client=None) -> dict[str, dict]:
    """{key: {"version", "etag", "size"}} of the latest version of every object under prefix/."""
    client = client or _client()
    out = {}
    for page in client.get_paginator("list_object_versions").paginate(Bucket=BUCKET, Prefix=prefix.rstrip("/") + "/"):
        for v in page.get("Versions", []):
            if v.get("IsLatest"):
                out[v["Key"]] = {"version": v["VersionId"], "etag": v["ETag"].strip('"'), "size": v["Size"]}
    return out


def fetch(area: str, rel: str, entry: list, dest: Path, client=None) -> Path:
    """The entry's exact version from the bucket to dest, checked against its checksum. A file already at dest with
    the right bytes is kept."""
    dest = Path(dest)
    try:
        check(dest, entry)
        return dest
    except Mismatch:
        pass
    client = client or _client()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    kw = {"VersionId": entry[2]} if entry[2] and entry[2] != "null" else {}
    client.download_file(BUCKET, f"{AREAS[area][1]}/{rel}", str(tmp), ExtraArgs=kw or None)
    try:
        check(tmp, entry)
    except Mismatch:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)
    return dest


# ---- writing the list ----

def make(area: str, root: Path, prefix: str, objects: dict[str, dict], forms: Optional[dict] = None,
         progress: Callable[[int], None] = None) -> tuple[dict, dict]:
    """The checksum list of an area from its local files and the bucket's listing ({key: {version, etag, size}}).
    Only files whose bucket copy is the local file go in. Returns (list, problems), problems being
    {"not in the bucket": [...], "bucket copy differs": [...]}; the bucket's objects with no local file are left out
    (counted as "only in the bucket")."""
    files, problems = {}, {"not in the bucket": [], "bucket copy differs": []}
    local = local_files(root)
    for i, (rel, f) in enumerate(local.items()):
        o = objects.get(f"{prefix}/{rel}")
        if o is None:
            problems["not in the bucket"].append(rel)
        elif o["size"] != f.stat().st_size or ("-" not in o["etag"] and o["etag"] != md5(f)):
            problems["bucket copy differs"].append(rel)     # a multipart upload's etag is no md5: size checked only
        else:
            files[rel] = [sha256(f), o["size"], o["version"]]
        if progress and i % 1000 == 999:
            progress(i + 1)
    only = len({k for k in objects if k.startswith(prefix + "/")} - {f"{prefix}/{r}" for r in local})
    out = {"area": area, "bucket": BUCKET, "prefix": prefix, "made": datetime.date.today().isoformat(),
           "only in the bucket": only, "files": files}
    if forms is not None:
        out["forms"] = {u: f for u, f in forms.items() if f["file"] in files}
    return out, problems


def bulk_forms(fetched: Iterable[str]) -> dict[str, dict]:
    """{url id: {"file", "site", "sector"}} of a scrape's kept rows (fetched.jsonl lines); the file is the path under
    the area's pdf/ folder, as the training export reads it (pdf/<sector>/<file name>)."""
    out = {}
    for line in fetched:
        r = json.loads(line)
        if r.get("kept"):
            out[r["url_id"]] = {"file": f"{r['sector']}/{r['file_name']}", "site": r.get("domain") or r.get("host"),
                                "sector": r["sector"]}
    return out


def write(area: str, manifest: dict, registry: Path = REGISTRY) -> Path:
    registry = Path(registry)
    registry.mkdir(parents=True, exist_ok=True)
    f = registry / f"{area}.json"
    f.write_text(json.dumps(manifest, indent=0, sort_keys=True) + "\n")
    return f
