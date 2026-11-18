---
name: key-inventory
description: Count how much validated work sits outside the flat-structure benchmark's key and tuning set, without rebuilding them - the forms and pages a rebuild would bring in, the option groups and split values added or removed on pages already in, new forms by split side, and the forms still waiting for a structure check. Read-only. Use when Andrew asks how many new forms, pages, groups or fields are ready for the key, how much work is outside the key or the benchmark, what a rebuild would add, or whether it is worth updating the key yet. To actually rebuild, use update-key instead.
---

# Inventory of the work outside the key

Andrew, 2026-11-17: "get an inventory of how much work is outside the key". The answer to "how many new groups and
new forms are ready to be added to the key?", without changing the key.

**Read-only.** The script builds the benchmark key and the tuning set into a temporary folder, using a copy of the
permanent page pick (`runs/benchmark/picks.json` is not written), compares them with the live sets
(`runs/benchmark/key`, `runs/benchmark/dev_key`) and deletes the folder. Nothing in `runs/`, the blueprints or the
picks changes, so run it whenever asked, no confirmation needed.

## 1. Run it

From the petey-dataset root (about 15 seconds):

    venv/bin/python .claude/skills/key-inventory/scripts/inventory.py

Add `--json` for the lists behind the counts (the new forms' ids, the pages changed), when Andrew wants to see which.

## 2. What the lines mean

Per set (benchmark key, then tuning set):

- **pages now / after a rebuild**: the live set's pages and what `update-key` would leave.
- **new forms, new pages**: forms with a fresh structure check (S) that are not in the set yet, with their pages by
  benchmark set, fields, option groups (groups of choice boxes) and split values (text groups: dates, phones, IDs,
  digit runs). The tuning set's new forms are the same forms' other pages, so do not add the two counts of forms.
- **new forms by split side**: train / val / test from split v2 (`runs/inventory/formats/v2/split.json`); "no side
  yet" means the form needs a side before it counts on the test or train side.
- **pages already in that changed**: re-encoding from the current blueprints: option groups and split values added
  (+) or removed (-), and the net change in fields. Recent grouping or field work on the review page shows up here.
- **pages a rebuild drops**: only pages ignored on the review page since the last build; normally absent.

Then for the key as a whole:

- **waiting outside the key**: forms validated by name but with no structure check (they come in once they get an S;
  Andrew, 2026-11-04: "leave them out until they get an S"), forms never reviewed, forms ignored.
- **picked forms kept anyway**: forms already in the pick that lost their S or were ignored since; the pick is
  permanent, so they stay (report the counts).

## 3. Report to Andrew

Short and plain, no command lines ([[feedback-no-cli-flags]]), structure counts first
([[feedback-benchmark-structure-only]]):

1. New forms and pages for the key (and the tuning set's extra pages), by set, with fields and the new option groups /
   split values.
2. Groups and fields added or removed on pages already in.
3. New forms with no split side yet, if any.
4. Forms waiting for a structure check, and picked forms kept anyway.
5. Offer the rebuild (`update-key`); don't run it unasked.

Name a handful of forms only as links (`http://localhost:5005/#review/<id>`), per `docs/LINKS.md`.
