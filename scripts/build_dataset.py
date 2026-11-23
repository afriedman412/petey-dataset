"""Build the dataset from a commit (petey/docs/PLAN_DATASET_BUILD_2026-11-22.md, step 2; what is built:
petey_dataset/build.py). Into runs/builds/<short commit>/; only the latest build is kept (Andrew, 2026-11-22: "these
forms are not going to change and the blueprints are versioned in git"), so a new build removes the one before.

    1. building HEAD: refuses while any input has uncommitted changes (Andrew, 2026-11-22: "refuse sounds fine") and
       names them; commit first. Review drafts (runs/drafts, unsaved) are never inputs.
    2. a clean checkout of the commit (git worktree under runs/builds/.work-<commit>)
    3. its blanks: every file in the commit's registry/pdfs/source_pdfs.json, checked against its checksum, linked in
       (this checkout's source_pdfs/ when the bytes match, else fetched from the bucket into runs/builds/.blanks/;
       source_pdfs/ itself is never written)
    4. petey_dataset.build in that checkout, then the checkout removed

    PYTHONPATH=. venv/bin/python scripts/build_dataset.py [--commit REV] [--classes 1|3] [--fold-seed N] [--bulk]

    --bulk: the bulk half too (petey_dataset.bulk): the scraped PDFs linked in from registry/pdfs/<area>.json
    (checked against their checksums, fetched from the bucket when not here), and a `both` arm.
"""
from __future__ import annotations

import argparse
import collections
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import petey_dataset as D  # noqa: E402
from petey_dataset import pdfs as P  # noqa: E402

BUILDS = D.RUNS / "builds"
BLANKS = BUILDS / ".blanks"
# what a build reads; uncommitted changes under any of these stop a build of HEAD
INPUTS = ["blueprints", "runs/hand_review", "runs/benchmark/split.json", "runs/benchmark/ignored_pages.json",
          "runs/benchmark/ignored_fields.json", "runs/benchmark/train", "runs/benchmark/val", "runs/benchmark/test",
          "registry", "petey_dataset", "scripts/build_dataset.py", "pyproject.toml",
          # the bulk half's recorded passes (petey_dataset.bulk)
          "runs/training/screen/decide.json", "runs/benchmark/bulk_excluded.json", "runs/training/v1/ffd_ignore.json"]
BULK_FILES = BUILDS / ".bulk"


def git(*args, cwd=ROOT, check=True) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=check).stdout.strip()


def dirty(root: Path = ROOT, inputs=INPUTS) -> list[str]:
    """Input paths with uncommitted changes (modified, staged or untracked), as git status prints them."""
    out = git("status", "--porcelain", "--untracked-files=all", "--", *inputs, cwd=root)
    return [l for l in out.splitlines() if l.strip()]


def link_blanks(work: Path, log=print) -> dict:
    """Every listed blank into <work>/source_pdfs at its listed path, its bytes checked."""
    files = P.load("source_pdfs", registry=work / "registry" / "pdfs")["files"]
    dst_root = work / "source_pdfs"
    if dst_root.is_symlink() or dst_root.exists():
        shutil.rmtree(dst_root) if dst_root.is_dir() and not dst_root.is_symlink() else dst_root.unlink()
    n = {"local": 0, "fetched": 0}
    for i, (rel, entry) in enumerate(sorted(files.items()), 1):
        src = D.SOURCE_PDFS / rel
        try:
            P.check(src, entry)
            n["local"] += 1
        except P.Mismatch:
            src = P.fetch("source_pdfs", rel, entry, BLANKS / rel)
            n["fetched"] += 1
        d = dst_root / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        d.symlink_to(src.resolve())
        if i % 1000 == 0:
            log(f"  {i} / {len(files)} blanks checked")
    return n


def link_bulk(work: Path, log=print) -> dict:
    """The scraped PDFs the bulk half reads (registry/pdfs/<area>.json), each checked against its checksum and linked
    into <work>/runs/acquisition/<area>/pdf: this checkout's copy when the bytes match, else fetched from the bucket
    into runs/builds/.bulk/<area>/."""
    from petey_dataset import bulk as BK
    n = collections.Counter()
    for area in BK.AREAS:
        files = P.load(area, registry=work / "registry" / "pdfs")["files"]
        local, dst_root = P.AREAS[area][0], work / "runs" / "acquisition" / area / "pdf"
        for i, (rel, entry) in enumerate(sorted(files.items()), 1):
            src = local / rel
            try:
                P.check(src, entry)
                n["local"] += 1
            except (P.Mismatch, FileNotFoundError):
                src = P.fetch(area, rel, entry, BULK_FILES / area / rel)
                n["fetched"] += 1
            d = dst_root / rel
            d.parent.mkdir(parents=True, exist_ok=True)
            d.symlink_to(src.resolve())
            if i % 2000 == 0:
                log(f"  {area}: {i} / {len(files)} PDFs checked")
    return dict(n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--classes", type=int, default=1, choices=[1, 3])
    ap.add_argument("--fold-seed", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--bulk", action="store_true", help="the bulk half too (petey_dataset.bulk) and the both arm")
    a = ap.parse_args(argv)
    commit = git("rev-parse", a.commit)
    short = commit[:8]
    if commit == git("rev-parse", "HEAD"):
        d = dirty()
        if d:
            print(f"REFUSED: {len(d)} input files have uncommitted changes; commit them first:")
            for l in d[:20]:
                print("  " + l)
            if len(d) > 20:
                print(f"  ... and {len(d) - 20} more")
            return 2
    out = BUILDS / short
    if out.exists():
        print(f"{out.relative_to(D.ROOT)} exists: this commit is built")
        return 0
    BUILDS.mkdir(parents=True, exist_ok=True)
    work, tmp = BUILDS / f".work-{short}", BUILDS / f".tmp-{short}"
    for p in (work, tmp):
        if p.exists():
            git("worktree", "remove", "--force", str(p), check=False) if p == work else None
            shutil.rmtree(p, ignore_errors=True)
    t0 = time.time()
    print(f"building {short} ...", flush=True)
    git("worktree", "add", "--detach", str(work), commit)
    try:
        print("blanks:", link_blanks(work, log=lambda s: print(s, flush=True)), flush=True)
        if a.bulk:
            print("bulk PDFs:", link_bulk(work, log=lambda s: print(s, flush=True)), flush=True)
        cmd = [sys.executable, "-m", "petey_dataset.build", str(tmp), "--classes", str(a.classes),
               "--workers", str(a.workers)] + (["--fold-seed", str(a.fold_seed)] if a.fold_seed is not None else []) \
            + (["--bulk"] if a.bulk else [])
        env = {**__import__("os").environ, "PYTHONPATH": str(work), "PETEY_DATASET": str(work)}
        r = subprocess.run(cmd, cwd=work, env=env)
        if r.returncode:
            print(f"FAILED (exit {r.returncode}); nothing kept")
            shutil.rmtree(tmp, ignore_errors=True)
            return r.returncode
    finally:
        git("worktree", "remove", "--force", str(work), check=False)
        shutil.rmtree(work, ignore_errors=True)
    tmp.rename(out)
    for old in BUILDS.iterdir():                 # the latest only
        if old != out and not old.name.startswith("."):
            shutil.rmtree(old)
            print(f"removed the build before: {old.name}")
    print(f"done: {out.relative_to(D.ROOT)} in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
