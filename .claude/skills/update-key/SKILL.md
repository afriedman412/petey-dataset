---
name: update-key
description: Update the benchmark key by side (runs/benchmark/train, val and test) from the structure-checked blueprints - give new forms their sides automatically, run the leakage check, build every page of every form on its side, and report what changed. Build only, no predictions and no scoring. Use whenever Andrew asks to update, rebuild, refresh or regenerate the key, the benchmark or the sides, or says new forms were accepted and should go in. To only count what a rebuild would bring in, use key-inventory instead.
---

# Update the key

The rules are in `docs/DATASET_RULES.md`; the plan behind this is `petey/docs/PLAN_ONE_SPLIT_2026-11-18.md`. All the
work is in one command; this skill runs it and reports.

A rebuild is Andrew's to ask for; once asked, run it with no further confirmation. Giving new forms their sides is
part of it and needs no sign-off (Andrew, 2026-11-22: "I'm trusting you for sides! it's the whole point of
automating it"). It writes nothing to the blueprints.

## 1. Run it

From the petey-dataset root (a few minutes; the leakage check is the slow part):

    PYTHONPATH=. venv/bin/python scripts/update_key.py

It does, in order: refreshes the leakage tool's page cache and image vectors for new or changed pages; reads the title
and issuer of any form not read yet (Haiku, one call a form, into `runs/hand_review/form_about.json`; dataset
bookkeeping, not for production: petey/docs/TODO.md); gives every
structure-checked form with no side its side (a copy takes its original's side, else its publisher's, else the side
furthest below its share of fields) and writes them to the side file (`runs/benchmark/split.json`); runs the leakage
check; builds every page of every structure-checked form on its side, empty pages included, page PDFs too; compares
with the last build; saves the report to `runs/benchmark/builds/<date>.json`.

**If any publisher has forms on more than one side, the command stops before building** and lists them with their
sides' form counts. Settling them moves forms, a re-split (a new split version), so it is Andrew's call: show him the
publishers and their forms as links, and don't rebuild until he says.

**If the leakage check fails, the command stops before building** and names the report
(`runs/leakage/benchmark_split_<date>/report.md`). Read its "Over a bar" table and show Andrew the flagged pages and
the training pages they match, as links. Don't rebuild until he says how to settle them.

## 2. Report to Andrew

Short and plain, no command lines ([[feedback-no-cli-flags]]), structure counts first
([[feedback-benchmark-structure-only]]):

1. Per side (train / val / test), before -> after: forms, pages with fields, empty pages, fields; a small table.
2. The new forms' sides: how many by copy, publisher and balance, and the copies and publisher matches by name, each a
   link (`http://localhost:5005/#review/<id>`, per `docs/LINKS.md`).
3. The leakage check: pass, or the flagged pages (step 1).
4. Forms in and out per side, pages changed on forms already in (fields before -> after), forms left out of the build.
5. The split version used, the forms with no known publisher (as links) and the bulk forms left out of training.
   Also the names merged (spelling variants, divisions), if he asks.
6. What waits outside: structure checks out of date, forms reviewed with no structure check, forms ignored.
7. One line: the new pages have no predictions yet (the scorer counts them as empty answers until a method runs on
   them).

Until the consumers move over (step B of the plan), the old two-page key (`runs/benchmark/key`) and the tuning set
stay where they are and are no longer rebuilt; the report gives the old key's pages per side for comparison.

## 3. Record it

Put the date and the sides' forms / pages in the flat-structure-benchmark memory and the RESUME HERE memory. Don't
commit anything unless asked ([[feedback-working-preferences]]).
