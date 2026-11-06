# Outside methods on the flat-structure benchmark (2026-11-05 / 06)

Every method on the benchmark key's 1,693 pages (92,037 fields), scored with `eval/benchmark_score.py` (match:
overlap >= 0.5, or inside / on the same line). Petey's light path is the `light` row. Runners:
`eval/benchmark_baselines.py` (the VLMs, Textract), `eval/benchmark_ffd.py` (FFDNet-L / -S, FFDetr, commonforms
venv), `eval/benchmark_nutrient.py` (Nutrient SDK, its own venv). Predictions in `runs/benchmark/predictions/<arm>`,
the services' replies as they came in `runs/benchmark/baseline_raw/<arm>`, costs in
`predictions/baselines_log.jsonl`.

## All 1,693 pages

| method | fields P / R / F1 | typed right | text F1 | choice F1 | printed F1 | groups F1 | splits P / R |
|---|---|---|---|---|---|---|---|
| light | 85.0 / 88.4 / **86.7** | 97.5 | 83.4 | 87.9 | 69.6 | 69.2 | 70 / 45 |
| ffdnet_l | 91.6 / 90.6 / **91.1** | 97.2 | 87.7 | 92.6 | 12.4 | 0.0 | 0 / 23 |
| ffdnet_s | 91.9 / 89.3 / **90.6** | 97.2 | 86.7 | 93.3 | 12.4 | 0.0 | 0 / 26 |
| ffdetr | 92.6 / 68.8 / **79.0** | 97.8 | 77.9 | 77.2 | 0.4 | 0.0 | 0 / 21 |
| nutrient | 95.7 / 78.1 / **86.0** | 98.3 | 83.0 | 89.5 | 53.4 | 0.0 | 0 / 18 |
| textract-forms | 77.3 / 55.8 / **64.8** | 96.5 | 53.4 | 85.2 | 0.0 | 0.0 | 0 / 17 |
| azure-layout | 86.3 / 27.5 / **41.7** | 97.3 | 0.9 | 93.6 | 0.0 | 0.0 | 0 / 2 |
| azure-layout-cells | 78.5 / 55.3 / **64.9** | 97.1 | 48.4 | 93.6 | 0.0 | 0.0 | 0 / 4 |
| claude-opus-5 | 87.2 / 88.3 / **87.8** | 97.4 | 86.4 | 85.5 | 51.5 | 82.0 | 67 / 78 |
| gpt-6.1-sol | 93.3 / 94.6 / **94.0** | 96.4 | 90.2 | 95.2 | 47.6 | 82.8 | 80 / 90 |
| gemini-4-argon | 95.1 / 95.3 / **95.2** | 97.3 | 92.3 | 95.6 | 59.2 | 82.6 | 79 / 91 |

## Without the 278 pages CommonForms trained on (1,415 pages)

FFDNet and FFDetr were trained on CommonForms; 260 key pages are CommonForms training pages and 18 validation pages,
all from the SafeDocs crawl (government corpus, business, first batch). The list:
`runs/benchmark/commonforms_seen.json` (key and tuning set). Taking them out moves FFDNet-L by half a point.

| method | fields P / R / F1 | typed right | text F1 | choice F1 | printed F1 | groups F1 | splits P / R |
|---|---|---|---|---|---|---|---|
| light | 84.6 / 88.4 / **86.5** | 97.2 | 83.1 | 87.1 | 70.0 | 68.7 | 69 / 44 |
| ffdnet_l | 91.2 / 90.0 / **90.6** | 97.1 | 87.2 | 91.6 | 15.0 | 0.0 | 0 / 25 |
| ffdnet_s | 91.8 / 89.1 / **90.4** | 97.0 | 86.4 | 92.9 | 15.0 | 0.0 | 0 / 26 |
| ffdetr | 92.6 / 68.7 / **78.8** | 97.7 | 77.7 | 77.0 | 0.2 | 0.0 | 0 / 20 |
| nutrient | 95.8 / 76.6 / **85.2** | 98.1 | 82.1 | 88.4 | 50.8 | 0.0 | 0 / 17 |
| textract-forms | 76.8 / 54.8 / **63.9** | 96.4 | 52.3 | 84.9 | 0.0 | 0.0 | 0 / 16 |
| azure-layout | 85.9 / 27.0 / **41.1** | 97.2 | 1.0 | 93.3 | 0.0 | 0.0 | 0 / 3 |
| azure-layout-cells | 78.0 / 55.8 / **65.1** | 96.9 | 49.1 | 93.3 | 0.0 | 0.0 | 0 / 4 |
| claude-opus-5 | 87.1 / 88.5 / **87.8** | 97.4 | 86.2 | 86.0 | 51.9 | 81.1 | 66 / 78 |
| gpt-6.1-sol | 92.7 / 94.4 / **93.6** | 96.4 | 89.8 | 94.8 | 47.1 | 82.8 | 80 / 94 |
| gemini-4-argon | 94.8 / 95.2 / **95.0** | 97.3 | 92.1 | 95.6 | 59.0 | 81.6 | 80 / 94 |

## Fields found F1 by domain (domains.json)

| domain | pages | fields | light | ffdnet_l | ffdnet_s | ffdetr | nutrient | textract-forms | azure-layout | azure-layout-cells | claude-opus-5 | gpt-6.1-sol | gemini-4-argon |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (none) | 323 | 18273 | 85.4 | 92.6 | 92.0 | 81.6 | 87.1 | 61.9 | 42.6 | 71.9 | 92.1 | 96.2 | 96.5 |
| tax | 239 | 14209 | 85.3 | 87.9 | 88.9 | 77.9 | 74.1 | 55.6 | 29.1 | 57.3 | 86.0 | 92.7 | 94.7 |
| finance | 227 | 10214 | 85.3 | 89.0 | 87.3 | 79.6 | 85.2 | 70.3 | 40.6 | 59.6 | 88.8 | 95.2 | 95.8 |
| permits and licensing | 179 | 8483 | 88.2 | 93.1 | 92.8 | 78.7 | 92.8 | 69.2 | 46.7 | 64.6 | 87.9 | 93.0 | 94.7 |
| transport and vehicles | 74 | 4643 | 90.6 | 93.4 | 92.8 | 77.1 | 90.8 | 72.6 | 53.0 | 64.0 | 89.3 | 97.8 | 97.8 |
| insurance | 72 | 5117 | 87.4 | 90.4 | 89.9 | 73.0 | 84.4 | 66.4 | 44.5 | 66.2 | 87.7 | 94.1 | 95.3 |
| courts and legal | 66 | 3308 | 82.5 | 90.9 | 89.1 | 75.7 | 84.7 | 60.5 | 45.4 | 67.2 | 89.2 | 95.9 | 95.8 |
| immigration and travel | 66 | 3648 | 88.8 | 87.6 | 87.0 | 86.0 | 86.3 | 70.3 | 35.7 | 52.4 | 82.0 | 83.7 | 91.4 |
| benefits and social services | 63 | 3132 | 85.8 | 89.2 | 88.9 | 76.7 | 88.8 | 68.2 | 50.7 | 68.3 | 78.4 | 84.6 | 90.2 |
| employment | 62 | 3660 | 91.4 | 93.9 | 93.4 | 82.9 | 90.4 | 63.5 | 34.4 | 68.5 | 87.9 | 95.3 | 96.7 |
| real estate and mortgage | 58 | 3180 | 86.1 | 91.0 | 88.8 | 72.8 | 79.9 | 59.5 | 35.2 | 62.1 | 89.6 | 95.9 | 95.7 |
| civic and records | 57 | 2872 | 87.2 | 91.3 | 90.5 | 77.2 | 88.4 | 76.5 | 47.9 | 60.0 | 87.6 | 95.3 | 96.6 |
| health | 54 | 3673 | 88.5 | 92.2 | 94.1 | 72.9 | 90.8 | 66.3 | 56.6 | 77.8 | 86.3 | 96.1 | 95.8 |
| education | 53 | 2188 | 88.3 | 95.0 | 93.6 | 83.0 | 92.6 | 68.3 | 47.2 | 64.2 | 74.7 | 85.2 | 85.2 |
| energy and environment | 47 | 2458 | 88.3 | 94.8 | 92.8 | 81.6 | 90.4 | 63.1 | 39.8 | 67.4 | 89.9 | 95.9 | 95.9 |
| other | 32 | 1635 | 89.6 | 93.7 | 91.3 | 82.3 | 92.4 | 67.0 | 43.1 | 67.8 | 87.6 | 96.6 | 97.0 |
| government contracting | 21 | 1344 | 85.5 | 86.4 | 90.2 | 78.1 | 84.5 | 59.8 | 32.4 | 69.8 | 90.9 | 97.3 | 98.0 |

## How each was run

- **VLMs** (Claude Opus 5, Gemini 4 Argon, GPT-6.1 Sol): one page image (long edge 2048 px) and the 2026-11-02
  prompt (what a field is, its box, the kinds, choice groups and date / phone / ID text groups), the same for each
  but for how a box is written (pixels; Gemini its native box_2d on 0-1000). Structured output, each model's own
  default effort, no fallback to another model. Batch jobs (half price).
- **FFDNet-L / -S, FFDetr**: as the commonforms package runs them (144 dpi; FFDNet imgsz 1600 with test-time
  augment, kept from 0.3; FFDetr kept from 0.4); every box with its score in `<arm>_all` for mAP.
- **Nutrient**: the SDK's detection model alone (`Vision.detect_forms()`, nutrient-sdk 1.0.13, evaluation mode, no
  AI labeling), kept from 0.5 as Nutrient's own proof of concept does.
- **Textract**: AnalyzeDocument FORMS on the flat PDF: selection elements as choice, VALUE blocks as text.
- **Azure Document Intelligence**: prebuilt-layout with key-value pairs on the flat PDF: unchecked selection
  marks as choice, key-value answer areas as text unless over a mark (`azure-layout`). `azure-layout-cells` adds its
  empty table cells as text fields, read from the same replies (blank answers mostly get no key-value answer area:
  on 20 pages 722 keys, 379 with an answer area, most of those checkboxes).
- **The light path** was run on the 69 key pages added since its last run ($0.18 of Jev), with the petey repo's
  `eval/benchmark_light.py --key / --out` pointed at the dataset (its default paths still point at petey/runs,
  gone since the split).

None of the outside methods but the VLMs gives groups or split values, so their groups F1 is 0 and their split
recall counts only one box drawn over a whole split value.

## Cost

| arm | spent (list price) |
|---|---|
| claude-opus-5 | $90.57 (the account ran out of credit at 1,102 pages; the other 591 sent 2026-11-06) |
| gemini-4-argon | $118.84, of which ~$63 the first batch, lost: the batch service ignored `response_json_schema` and 1,619 of 1,690 replies were outside the schema; rerun with `response_schema`. Logged at the regular price; Google lists a promotion to 2026-11-30 at half |
| gpt-6.1-sol | $21.34 |
| textract-forms | $84.65 |
| azure-layout (and -cells, derived) | $16.93 |
| light (the 69 new pages) | $0.18 |
| FFDNet-L / -S, FFDetr, Nutrient | local, free |

## Notes

- Gemini 4 Argon leads on fields found (95.2), text and choice; GPT-6.1 Sol is close (94.0) and they tie on groups
  (82.8 / 82.6) and split values (P 80 / R 90-91). Gemini beats FFDNet-L (91.1) in every domain but education
  (85.2 vs 95.0); GPT trails it in education, immigration, benefits, and permits (by 0.1).
- The light path (86.7) is below FFDNet-L, GPT and Gemini, level with Nutrient (86.0) and Claude (87.8); its
  printed F1 (69.6) is the best of all, its groups F1 (69.2) below the VLMs' (82-83).
- Nutrient is the most precise (P 95.7) but misses a fifth of the fields (R 78.1); FFDetr at the package's cut the
  same (R 68.8).
- Textract finds little on blank forms (R 55.8): its VALUE blocks are where an answer was read or expected.
- Azure finds the checkboxes (choice F1 93.6) but almost no blank text answer (text F1 0.9): 41.7 as built;
  with its empty table cells 64.9, level with Textract.
