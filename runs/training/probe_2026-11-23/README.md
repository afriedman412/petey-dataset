# What the detector learned: probe, text and position tests (2026-11-23)

Andrew, 2026-11-23: "what is our model learning", then how much printed text drives its decisions, and whether it
leans on where things sit on the page. Three tests on the 1,067 test pages of the by-side key, run on GPU boxes
(petey-probe; the probe of the bulk + manual model chained on petey-train after its run). None changes the dataset;
they read the models.

## The tests

**Probe (found vs missed fields).** A linear probe on each model's backbone features asks "key field here, or some
other region of the page?" for the fields the manual-only detector (build f3b20fb1, seed 1, cut 0.50) found and the
4,004 it missed. Hard negatives: same-size regions elsewhere on the page, half over print, half blank. Floors: raw
pixels and a random-weight RF-DETR. Plus linear CKA between models. Scripts: `probe_regions.py` (home: the regions),
`probe_feats.py` + `probe_fit.py` (box), `probe_box.sh` / `probe_chain.sh` (box chains), `probe_copy*.sh` (fill a box
from petey-train). Reports: `results_box/` (six models, petey-probe), `results_train/` (all seven, with the bulk +
manual model `both_s1`, petey-train).

Missed-field AUC at the projector layer: pixels 0.84, random 0.76, DINOv2 0.956 (L9), COCO 0.930, ours_s1 0.980,
both_s1 0.987, FFDetr 0.992 (found fields: 0.999 for all three trained models). The backbone mostly "sees" what the
detector misses; misses with a box under the cut look like a score / cut problem, misses with no box at all are where a
stronger representation still helps, and bulk pages move ours toward FFDetr's (CKA ours vs FFDetr 0.86, both vs FFDetr
0.89 at the projector).

**Text ablation.** Each test page rendered five ways: as is, words redrawn in Helvetica, in Courier, scrambled, and
blank (no words); typed underscores, leaders and typed checkboxes copied pixel-exact in every version. Scripts:
`text_ablate.py`, `ablate_predict.py` (ours_s1, FFDetr, FFDNet-L), `ablate_score.py`, `ablate_box.sh`. Report:
`results_ablate/ablate_report.md`. F1 orig / helv / cour / scramble / blank: ours 89.1 / 88.8 / 88.9 / 88.7 / 79.7,
FFDetr 87.6 / 87.6 / 88.6 / 87.6 / 72.2, FFDNet-L 86.7 / 85.8 / 85.9 / 85.5 / 70.4. Fonts and wording move none of
them more than a point; removing the words costs ours mostly precision, the other two recall. Too few CommonForms-seen
test pages (52) to show memorisation. Caveat: FFDNet-L here gets 86.7 against the benchmark's 90.1 on the same pages
(batched, on our renders, not one page at a time through its own renderer).

**Position test.** Each page's halves swapped at the least-ink seam (top / bottom on 1,058 pages, left / right on the
464 with a clean vertical seam), boxes mapped back, scored against the untouched key, with a control saved again and
not moved. Scripts: `swap_pages.py`, `swap_score.py`, `swap_box.sh`. Report: `results_swap/swap_report.md`. About a
point for every detector: little use of absolute position.

Staged, not run: `all_3c_box.sh` (all three tests on the three-class detector, `clean_3c.json` = the 1,051 test pages
it never trained on), paused 2026-11-23 for the bulk signature fix.

## What is kept out of git (cleanup 2026-11-24)

These folders were untracked and about 17,000 files; Andrew asked for them to be cleaned up. `.gitignore` now leaves
out the bulky outputs, which are copies or can be made again; the scripts, reports and results files above are in git.
Andrew keeps a local backup.

| left out | what | how to get it back |
|---|---|---|
| `results_ablate/preds/` | 16,007 per-page predictions (3 detectors x 5 versions x 1,067 pages), 160 MB | `ablate_box.sh` on a box |
| `results_ablate/key_test/` | a copy of the test key's pages (1,068 files) | `runs/benchmark/test` (committed) |
| `results_swap/swap_preds.tgz` | the swapped pages' predictions, packed, 13 MB | `swap_box.sh` on a box |
| `regions.json` | the probe's regions (17 MB) | `probe_regions.py` |
| `*.log`, `.DS_Store` | run logs | already ignored repo-wide |

The same cleanup left out the 2026-11-23 signature pass's bulk records (`candidates.jsonl`, `jobs.jsonl`,
`judge.jsonl`, 71 MB, which its commit 77c343e1 already left out) and its two sample-sheet folders (`sample/`,
`sample_added/`); the pass's result is recorded in `registry/recorded/signatures_bulk_added.json`.
