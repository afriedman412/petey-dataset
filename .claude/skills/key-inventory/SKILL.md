---
name: key-inventory
description: Count how much validated work sits outside the benchmark key by side, without changing anything - the new forms and the sides they would get (by copy, publisher or balance), forms and pages a rebuild would bring in per side, pages changed on forms already in, the sides' forms, pages (with fields and empty) and fields, and the forms still waiting for a structure check. Use when Andrew asks how many new forms, pages, groups or fields are ready for the key, how much work is outside the key or the benchmark, how big the train / val / test sides are, what a rebuild would add, or whether it is worth updating the key yet. To actually rebuild, use update-key instead.
---

# Inventory of the work outside the key

Andrew, 2026-11-17: "get an inventory of how much work is outside the key". The rules are in `docs/DATASET_RULES.md`.

This is the update-key command in preview: it gives the new forms their sides and builds the key in memory and a
temporary folder, skips the leakage check, and writes nothing: the side file, the side folders and the build record
stay as they are. (It refreshes the leakage tool's page cache and image vectors, which are caches, not the dataset.)
Run it whenever asked, no confirmation needed.

## 1. Run it

From the petey-dataset root (a minute or two, longer when many pages are new to the cache):

    PYTHONPATH=. venv/bin/python scripts/update_key.py --preview

Add `--json` for the lists behind the counts (each new form's side and how, forms in, pages changed) when Andrew
wants to see which.

## 2. Report to Andrew

Short and plain, no command lines ([[feedback-no-cli-flags]]), structure counts first
([[feedback-benchmark-structure-only]]):

1. Per side, the last build -> a rebuild now: forms, pages with fields, empty pages, fields.
2. The new forms and the sides they would get: how many by copy, publisher and balance; the copies and publisher
   matches by name, as links (`http://localhost:5005/#review/<id>`, per `docs/LINKS.md`).
3. Forms and pages in per side, pages changed on forms already in.
4. Publishers on more than one side and forms with no known publisher (the preview reads any new form's title and
   issuer first: a Haiku call a new form, saved to `runs/hand_review/form_about.json`).
5. What waits outside: structure checks out of date, forms reviewed with no structure check, forms ignored.
6. Offer the rebuild (update-key); don't run it unasked.
