# How the methods compare: summary (2026-11-08)

Ten ways to find the fields on a blank form, on Petey's flat-structure benchmark. Details and every table:
`docs/RESULTS_BASELINES.md` (branch `baselines`); per-style breakdowns: `docs/INVENTORY_FORMATS.md`, "Revisited
2026-11-08".

## The test

Each method gets one page of a form as a flat PDF (text layer, no fillable widgets, no metadata) and must return
every field on it: a box, a type (text / choice / printed, i.e. signatures and initials) and which fields belong
together (choice groups; dates, phone numbers and IDs written across several boxes). The answer key is 1,693 pages,
92,037 fields from forms checked by hand on the review page, from about 1,000 forms and several hundred publishers
(tax, permits, finance, insurance, courts, immigration, health and more). "Fields found" is F1: a found field counts
when its box overlaps a key field by half, or sits inside it or on the same line.

## Results

| method | what it is | runs | cost of the run | fields found (F1) | precision / recall | groups | split values | printed |
|---|---|---|---:|---:|---|---:|---|---:|
| Gemini 4 Argon | frontier VLM | Google API | $118.84 (~$56 clean) | **95.2** | 95 / 95 | 82.6 | yes (79 / 91) | 59 |
| GPT-6.1 Sol | frontier VLM | OpenAI API | $21.34 | **94.0** | 93 / 95 | 82.8 | yes (80 / 90) | 48 |
| FFDNet-L | open detector (CommonForms) | local | free | **91.1** | 92 / 91 | none | none | 12 |
| FFDNet-S | open detector, small | local | free | **90.6** | 92 / 89 | none | none | 12 |
| Claude Opus 5 | frontier VLM | Anthropic API | $90.57 | **87.8** | 87 / 88 | 82.0 | yes (67 / 78) | 52 |
| Petey light path | ours: page finder + screen + small models | local + a cheap API screen | ~$5 (est.) | **86.7** | 85 / 88 | 69.2 | partly (70 / 45) | **70** |
| Nutrient | commercial SDK, detection model | local (evaluation mode) | free here | **86.0** | 96 / 78 | none | none | 53 |
| FFDETR | open detector (CommonForms) | local | free | **79.0** | 93 / 69 | none | none | 0 |
| Azure Doc Intelligence (+ table cells) | commercial OCR service | Azure API | $16.93 | **64.9** | 79 / 55 | none | none | 0 |
| Amazon Textract (forms) | commercial OCR service | AWS API | $84.65 | **64.8** | 77 / 56 | none | none | 0 |

Costs are list prices for this run; VLMs ran as half-price batch jobs. Gemini's $118.84 includes about $63 for a
first batch whose replies came back in the wrong format (a clean run is about $56), and Google lists a further
half-price promotion until 2026-11-30. Per 1,000 fields: Claude about $0.98, Gemini about $0.61 (clean), GPT about
$0.23, the light path about $0.05 (estimated from its screen's spend on earlier runs: $2.05 for 684 pages, $0.18
for 69; its log records tokens, not dollars). Typing (text vs choice) is right 96-98% of the time for every method once a field
is found, so "fields found" is where they differ.

## What each does and does not do

- **Gemini 4 Argon and GPT-6.1 Sol** (best overall). Return everything the test asks for: boxes, types, choice
  groups and split values (a date across three boxes as one value). Strongest on text and choice alike. Weak spots:
  comb fields (a row of character boxes: 43-50 points below their average on comb-heavy pages) and circle checkboxes
  (5-7 points). Need a paid API and send the page out.
- **Claude Opus 5**. Same output as the other VLMs (groups 82, close to them), but finds fewer fields (87.8),
  weakest on education, benefits and immigration forms (75-82). The same comb and circle weak spots, circles worst
  (-13.5).
- **FFDNet-L / -S** (best free method). Open models trained on the CommonForms dataset; run on a laptop. Return
  boxes and types only: no groups, no split values, and almost never the printed type. 278 key pages are CommonForms
  training pages; without them FFDNet-L moves half a point (90.6). Weak spots: combs (-20), A4 pages (-4).
- **Petey light path** (ours). Finds candidate boxes from what is drawn on the page, screens them with a cheap model,
  then types and groups them with small trained models. The only non-VLM that returns groups (69) and split values
  (precision 70, recall 45), and the best at the printed type (70). Weak spots: answers in blank space with nothing
  printed for them (-11; the VLMs lose 0-5 there), combs (-20), shaded pages and A4 (-2 to -3). Plans in the petey
  repo: blank-space answers `docs/PLAN_LABEL_GRID_2026-11-07.md`; dotted, gray and pattern-filled lines
  `docs/PLAN_DOTTED_LINES_2026-11-08.md`.
- **Nutrient** (detection model only, no AI labeling). Very precise (96) but misses a fifth of fields (recall 78);
  some printed-type detection (53). No groups or split values. Checkboxes drawn as table cells sink it (-19). Free
  here in evaluation mode; production is licensed.
- **FFDETR**. Precise (93) but finds only 69% of fields. Falls apart on legal-size paper (-22), small type (-7) and
  small checkboxes (-10).
- **Azure Document Intelligence** (layout + key-value pairs). Finds checkboxes well (choice F1 94) but gives blank
  answers no answer area, so it finds almost no text fields (text F1 0.9; 41.7 overall). Counting its empty table
  cells as text fields brings it to 64.9. Good on drawn boxes and cells, poor on underlines and typed underscores.
- **Amazon Textract** (forms). Pairs labels with values, so it finds what follows a label and misses the rest
  (recall 56). The reverse of Azure: good on underlines and typed underscores (+11 to +15), poor on drawn boxes (-14)
  and checkboxes in table cells (-24).

## What changes the ranking

The kind of page matters, and not equally for every method (full table in `INVENTORY_FORMATS.md`):

- Combs are hard for everyone, the VLMs most. Blank-space answers are mostly the light path's problem. Circle
  checkboxes hit the VLMs.
- Azure and Textract depend on box style in opposite ways, so a test heavy in underlines favours Textract and one
  heavy in drawn boxes favours Azure.
- Font, type size, checkbox size and colour move any method by a few points at most.

So a test set's mix of looks can reorder methods; the proposed train / val / test split (`INVENTORY_FORMATS.md`,
version 2) keeps the mix the same on every side, and the methods keep their order on it.

## Caveats

- The answer key is Petey's own hand-checked blueprints. The VLM prompt states the same rules the key follows (what
  counts as a field, how dates and groups are drawn), so every VLM is told the rules; the detectors and services
  follow their own notion of a field.
- These scores are on the key of 2026-11-06 (1,693 pages). The key was rebuilt 2026-11-07 (1,951 pages); the new
  pages have no predictions yet.
- Pages with answers in blank space are being reviewed by hand (some may be dropped from the key), which would move
  the light path most.
