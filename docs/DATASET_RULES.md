# Dataset rules

The standing rules for the Petey dataset: what it is for, what goes in, how it is split and how it is judged. Plans,
results, skills and memory point here instead of restating them. Edited in place: when a rule changes, change the
line and its date. The reason and Andrew's words are kept where they exist. DRAFT 2026-11-21, for Andrew to check.

## What the dataset is for

- **Field detection first.** The primary goal is finding every field on a page (FFD). Field names do not matter for
  this as long as each is unique within its form; the naming standard (2026-10-24) still applies, for consistency.
- **Grouping is part of field detection since 2026-11-24** (text groups: a comb's value is only right when its boxes
  are found and grouped; "answers found" is the number closest to extraction, and decides which checkpoint is kept).
  Before that: **grouping was a stretch goal** (2026-11-21): option groups and split values are kept and scored as information, but
  nothing trained so far comes near the frontier models on them. How best to score grouping (`GROUPING_METRICS.md`,
  the 2026-11-16 discussion) is saved for later work.
- **Inputs are clean digital PDFs.** Scans are out of scope, mainly because of handwriting. Resilience to tilt and
  noise is measured as its own test (2026-11-21), never mixed into the key.

## What a field is

- **Anything on the page that could hold information is a field** (2026-10-31): office-use boxes, signature lines,
  court headers, whether or not anything reads them yet.
- **Three types:** text, choice, printed (hand-written). Printed is signatures and initials only (2026-11-04); a
  "print name" box is text, and so is a middle initial or a name's initials (2026-11-21).
- **A blueprint is built from the blank form**, never from a filled copy (2026-11-16).
- **Where the page and the widget metadata disagree, the page wins** (a YES / NO text box is a yes / no pair).
- **A checkbox or radio button is its printed box or circle**, not the publisher's widget inside or around it
  (2026-11-22: the k-fold's misses showed both; `runs/sweeps/checkbox_snap_2026-11-22`).
- **A comb is its printed boxes, one field a box, the boxes one text group** (Andrew, 2026-11-24: every system draws
  combs differently and the line between a comb and a standalone field is unclear, "so the most parsimonious
  solution is to just try to construct logical groups as part of the FFD process"). Dollars | cents are a comb of
  two (this replaces "dollars and cents are one field" of 2026-11-22). Pre-filled boxes count as boxes. A field
  divided at its labels on the review page is left as cut. A group's kind comes from the taxonomy
  (`petey_dataset/split_types.py`: date, phone, ID, currency, postal code, state, unit, quantity, text, time;
  unclear is ID). Dates and SSNs printed in parts stay parts, joined the same way. Neighbouring chunks of one value
  that were never grouped (ZIP+4) stay as they are: linking them by rule made things worse.
- **A date written into a sentence is not a group** (Andrew, 2026-11-24: "anywhere where the date is expressed in
  text", the notary "this ___ day of ___, 20___"): each blank is its own field.
- **Grouping is text groups only** (2026-11-24): combs, dates / phones / IDs in boxes. Choice groups are kept in the
  key and scored as information but are "a different type of logic" and stay out of grouping.
- **A field in a table cell is the whole cell, its caption included** (Andrew, 2026-11-22: "a cell field should contain
  its caption. the field should be the entire cell"). Open: where that is ambiguous (several answers sharing one cell
  with no rule between them, a caption above the cell rather than in it).

## Manual and bulk forms

- **Manual forms** are validated by a person on every page with a structure check (S); nothing else counts (Andrew,
  2026-11-22: "the 'every field checked' rule was for when naming was the focus. since FFD is the main goal now,
  structure is all that matters"). The saved blueprint is the answer, for tests and for training.
- **Bulk forms** are scraped. Their labels are the publisher's boxes, improved by automatic passes: stacked duplicates
  and thin slivers removed, publisher text boxes that are signature places typed printed (the signature judge and Jev,
  2026-11-13), and signature places the publisher drew no box for added as printed fields (the 2026-11-23 signature
  pass, 7,520 on 4,855 pages, `registry/recorded/signatures_bulk_added.json`). No painting since 2026-11-23 (Andrew:
  "ambiguity in the training data is normal, painting is adding to the problem"): the page trains as the PDF shows it,
  other fields the publisher left unboxed included. Publisher boxes are incomplete and
  inconsistent: on 192 validated bulk forms (2026-11-23), 96.1% of publisher boxes are real fields and 90.5% of real
  fields have one, and about one box in ten had to be moved or reshaped; across all 1,851 checked forms with
  publisher widgets, 13% of fields needed a fix (petey/docs/RESULTS_PUBLISHER_WIDGETS_2026-11-23.md). FFDNet is not perfect
  either (93.0 on our test pages). So bulk labels are trusted for training, never for testing.
- **Validation is per form.** A bulk form that gets validated becomes a manual form, and takes a side like any other.
- **An automatic labelling pass is checked before training on it** (2026-11-13): scored against the validated bulk
  forms, sampled for Andrew on pages nobody has checked, and its class numbers checked against a page with known
  answers. Manual forms need none of this; the validation is the check.

## Which forms and pages go in

- **Duplicates are filtered upstream**, before any of the rules below: exact copies of a form are archived; different
  forms on one layout stay two forms.
- **Ignored forms and ignored pages stay out of everything**: the key, training and scoring (2026-11-03, 2026-11-21).
  Ignored forms are usually too annoying to label or otherwise ambiguous. "Ignored is ignored": a form ignored after
  it entered the key leaves it too (its page pick is kept, so it returns as it was if un-ignored).
- **Every page of a form goes with the form.**
- **Pages with no fields:** from manual forms, included on every side (a validated empty page really is empty); from
  bulk forms, excluded (a publisher drawing no box is no evidence the page has no fields) (2026-11-21).

## Splits

- **One split for everything** (2026-11-18, `petey/docs/PLAN_ONE_SPLIT_2026-11-18.md`): every model trains on the
  train side, chooses its cut-offs on val and is reported on test. The tuning set (`dev_key`) is retired; the
  two-pages-a-form pick (`picks.json`) retires when the by-side key is built.
- **By form, never by page.** Manual forms only are split train / val / test, 70 / 15 / 15 by fields.
- **Bulk forms are all training data**, except bulk pages that copy a manual val or test page, which the leak screen
  drops, and bulk forms from a val or test publisher (below).
- **Identical data never sits on both sides.** A near-copy (another edition, a re-hosted copy, a state version of a
  template) takes the side of its original.
- **One source on one side**: forms of one publisher or template group never straddle. This is open while leakage is
  studied; so far copies matter, look does not, and composition somewhat, so it may prove moot. **A form's publisher
  is its issuer** (2026-11-22, petey/docs/PLAN_PUBLISHERS_2026-11-22.md): the organization whose form it is, as the
  form names it, not the site it was downloaded from (township sites re-host state treasury forms; banks host vendors'
  forms). Read off each form by a model and recorded in `runs/hand_review/form_about.json` (`petey_dataset.publisher`):
  a local government by itself and its state, a state or national agency by its place and name, an organization by
  its name; spelling variants on one site merged. A form that names no issuer falls back to its download site, else
  counts as its own publisher. A state or national agency's divisions count as the agency (coarser is fine).
- **Bulk forms from a val or test publisher leave training** (Andrew, 2026-11-22: "lets just drop the bulk forms that
  would straddle the split. we can add them back in again later if we decide the data leakage isn't an issue"): each
  key update writes them to `runs/benchmark/bulk_excluded.json`, which the training export reads (on split version 3:
  490 forms, 1,154 pages, 32,456 fields of the pool's 17,775 / 37,041 / 1,016,423).
- **Sides are recorded, permanent and versioned** (versions: Andrew, 2026-11-22). The split lives in a tracked file
  (`runs/benchmark/split.json`, `petey_dataset.split`) that only grows within a version; a form never changes side
  once assigned. Moving forms is a re-split, Andrew's call: the old version is frozen in `runs/benchmark/splits/`, the
  new one marks each moved form with its old side, the date and why, and every key build records the version it
  used. Version 2: split v2 with the 2026-11-12 additions. Version 3 (2026-11-22, Andrew: "minimal move is fine"):
  the 71 publishers on two sides each moved whole to the side holding most of their fields (104 forms). A new manual
  form gets its side by rule, recorded with the date and how (2026-11-18): a copy (any page at SSCD whole page 0.8 or
  more, or wording 0.6 or more, against an assigned form) takes its original's side and
  group; else its publisher's side; else the side furthest below its 70 / 15 / 15 share of fields, seeded for ties.
- **Sides are assigned automatically, by the rule above, with no sign-off** (Andrew, 2026-11-22: "I'm trusting you for
  sides! it's the whole point of automating it"). Each run reports every assignment and why. A new form's publisher is
  its recorded one, matched exactly; a key update stops if any publisher has forms on two sides.
- **Balance is checked, not forced:** field shares, domain, level, look, and publisher concentration (the top 10
  publishers' share of test fields; 53.5% on the old test side by site; 25.5% by issuer on 2026-11-22, before the
  re-split). Re-balancing moves forms, so it is Andrew's call
  (2026-11-18).
- **The k-fold runs for confidence intervals are the one exception**: they rotate the manual forms through folds,
  under the same grouping rules, and the folds are recorded too. Decided 2026-11-22: the folds train on manual forms
  only (same recipe as the main model, only the training data differs); seven folds the size of the test side, one
  of them the test side itself (trained on the train side, cut-offs on val), so that fold lines up page for page with
  the main bulk + manual model's test score; more data means repeating the seven folds with a new seed, not more
  folds.

## Leakage

- Judged with published, calibrated checks, never our own models' scores: wording (0.6), image copy detection (SSCD,
  whole page 0.8), layout (LTSim, only between pages with 5 or more fields each, bar 0.9; 2026-11-22). Formatting
  similarity is information only.
- **Checked with every key build** (2026-11-18; built 2026-11-22, `scripts/update_key.py`): a failing check stops the
  build at the flagged pairs, with links.

## Scoring and comparisons

- **Field finding first**: report the structure (S) counts before anything else.
- **Compared runs use identical methods**, and a local-only (fully offline) variant is always reported.
- **Results by domain**, with publisher-weighted and per-domain scores beside the pooled one (2026-11-10); costs,
  times and review load per field, never per form or page.
- **Test pages today** are each test form's two fullest pages (the key's page pick). Planned: every page of every
  test form, empty pages included (`petey/docs/PLAN_ONE_SPLIT_2026-11-18.md`).
- **The break** (2026-11-18): results on the by-side key are not comparable with the two-page key's. The old key and
  tuning set are kept as dated copies (`key_2026-11-18`, `dev_key_2026-11-18`) so old numbers stay reproducible, and
  are reported as a dated baseline.

## Training

- **The detector starts from COCO weights**, not FFDetr (2026-11-10, licensing caution).
- **No mirrored pages.** Small tilts, speckle and noise, at amounts chosen on val by pilot runs (2026-11-21).
- **Every training run records** its split file, seed and settings.
