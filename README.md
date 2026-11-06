# petey-dataset

The dataset behind Petey: the blueprints (`.bpt`, YAML; spec in `BPT SPEC v1.1.md`), the review records that say
what a person checked, and the flat-structure benchmark's answer key. Split out of `petey-2` on 2026-11-05 with its
history; the code that builds blueprints is the `petey` package, the page that reviews them is `petey-review`.

## What is here

- `blueprints/`: the library (the review page's `lib__` section). The other sections' blueprints are under
  `runs/<section>/blueprints/` (`je__` judge_eval, `fl__` flat, `bm__` benchmark, `mg__` manual_grabs, `fin__` finance,
  `pv__` private, `nov3__` nov3). `petey_dataset.SOURCES` lists them.
- `runs/hand_review/`: a form's verdicts and its structure stamp (`<id>.json`), the ignored forms, the form notes,
  the grids. `runs/group_review/`, `runs/field_add/`: the Groups and Add / remove tabs' records.
- `runs/benchmark/`: the key (`key/*.json`, one a page) and the tuning set (`dev_key/`), the permanent page pick
  (`picks.json`), the domains, the ignored pages and fields, the printed sheet's records. The key's page PDFs
  (`key/pages/`) are not in git: they rebuild from the blanks.
- `source_pdfs/`: the blanks, not in git. `scripts/fetch_blanks.sh` brings them down from S3; `push_blanks.sh` sends
  new ones up. `registry/sources/` holds each directory's manifest.
- `petey_dataset/`: the reader. Where each section keeps its blueprints, a form's working copy, parsed loading,
  verdicts and the structure stamp, the ignored lists, the split-value taxonomy, the printed tag. It imports nothing
  from `petey`, so the runner below and any outside scorer can use it alone. The root is `PETEY_DATASET` in the
  environment, else this directory.
- `eval/benchmark_key.py`, `benchmark_score.py`, `benchmark_printed.py`: the runner. The key builder encodes the
  STRUCTURE VALIDATED forms' picked pages; the scorer judges any method's predictions in the key's shape
  (`docs/BENCHMARK_SCORING.md`). `.claude/skills/update-key` is the rebuild procedure.

Everything else under `runs/` (caches, model calls, experiment outputs) is local and ignored; `.gitignore` says
exactly which records are the dataset.

## Setup

    ln -s ../petey-2/venv venv          # or any venv with pyyaml and pymupdf
    venv/bin/pip install -e .           # `import petey_dataset` from anywhere, root = this directory
    make test                           # or: PYTHONPATH=. venv/bin/python -m pytest

A blueprint commit stages nothing else (`.githooks/pre-commit`); `git config core.hooksPath .githooks` installs the
hooks, and the pre-push hook runs the tests.
