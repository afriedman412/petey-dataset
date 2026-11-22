# Library inventory: by publisher and by format, and a split by format

2026-11-06. Every form on the review page (3,530; 3,483 not ignored), 12,608 pages. Andrew's question: we can see how
many forms come from the IRS, but do we also have many one-off forms built from the same templates across
governments and organizations, which would carry little new information? Then a train / val / test split by format.

Files: `runs/inventory/formats/` (local, not in git): `forms.csv` (one row a form, every column below plus its
split), `pages.csv` (one row a page: which repeat group it is in), `split.json`, the scripts under `code/`.

## Short answer

- **The library is spread thin across publishers.** 1,938 publishers (web domain, e.g. irs.gov, ca.gov); 1,473 of
  them have one form. The IRS is the largest at 114 forms and 5% of the benchmark's fields; the top 10 publishers hold
  19% of the fields, the top 25 hold 32%.
- **Templates shared across organizations are rare.** Measured by wording page by page, 48 groups of forms (106
  forms, 3%) are the same template from different publishers: a state form re-posted by towns (NY RP-458, MN firearm
  application, WI EL-131, MA 3ABC, IL PTAX, NJ REG-27, NY absentee ballot), a standard form inside another (the W-9 in
  vendor packets, SBA 413, the ADA dental claim, IRP schedules across state DMVs), a vendor's template (the NIRMA job
  application in three Nebraska counties).
- **Repeats inside a publisher matter more.** 11.3% of all fields are on a page that repeats another page: 5.7% within
  the same publisher (USCIS 41% of its fields, CMS 36%, FINRA 57%, VA 25%, IRS 16%), 3.1% within the same form (the
  copies A / B / C of a 1099), 2.4% across publishers.
- **Looser "same kind of form"**: 386 forms (11%) have a close cousin from another publisher in similar wording, the
  largest being job applications (36 forms from 35 publishers), insurance / dental claims, NY county civil-service
  applications, building permits, dog licences, disability parking. Not the same template, but much the same fields.
- **Format barely moves the scores.** Light path, FFDNet-L and Gemini on the key, by how the PDF was made, whether the
  publisher made it fillable, publisher level, page repeats: the spread is a few points, and repeated pages are only
  about 2 points easier than unique ones. Pages of forms whose other pages are in the tuning set score no higher than
  forms from publishers never seen (light 86.8% vs 87.7%). So the overlap in the current key / tuning set is not
  inflating the light path's score.
- **A fifth of the pages have no fields**: 2,555 of 12,608 (instructions, notices). Page counts overstate content.

## Revisited 2026-11-08: looks read as the benchmark sees them, and a look-balanced split

The visual style pass of 2026-11-06 read the raw blanks, so borders drawn by fillable widgets were missing; the
benchmark's pages have them baked in. Redone on baked pages (`runs/inventory/formats/v2/`), with the classifier
fixes from building the blank-space list (fields inset in table cells, combs drawn as separate squares, fields
floating inside a large box). Key as rebuilt 2026-11-07 (1,951 pages); method scores on the 1,690 pages every method
has predicted. The 11-06 style numbers, method table and split below are superseded by this section.

**Text fields** (275,122): drawn box 27.9%, underline 24.4%, table cell 24.2%, typed underscores 15.2%, comb 3.2%,
**blank space 2.9%** (was 7.0%: most of the rest had widget borders), inside a large box 1.1%, part of a picture
1.0%. Checkboxes and fonts unchanged: square 67.6%, font glyph 17.2%, circle 5.0%; Helvetica / Arial 48%, Times 19%,
Calibri 12%.

**What is hard, by method** (score on that kind of page minus the method's overall score, points; bold = not noise;
full tables `v2/method_deltas.md`):

| page kind | key fields | light | FFDNet-L | FFDNet-S | FFDETR | Gemini | GPT | Claude | Azure | Nutrient | Textract |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (overall score) | 89,310 | 86.9 | 91.3 | 90.8 | 79.1 | 95.4 | 94.2 | 87.9 | 65.1 | 86.3 | 65.1 |
| text fields: drawn box | 28,664 | **-1.7** | -0.7 | -0.3 | -0.1 | **+1.2** | +1.4 | **+1.8** | **+8.1** | -1.3 | **-13.6** |
| text fields: underline | 24,000 | **+1.9** | **+1.7** | **+2.2** | +1.1 | **+1.5** | **+1.9** | **+2.0** | **-8.3** | **+3.6** | **+15.0** |
| text fields: typed underscores | 9,894 | **+3.3** | **+1.7** | +1.6 | **+2.9** | +0.2 | +1.2 | **-2.3** | **-12.4** | **+4.9** | **+11.3** |
| text fields: blank space | 1,798 | **-10.8** | -4.8 | **-7.2** | -0.9 | -2.9 | -0.3 | -4.9 | **-10.2** | -4.9 | **+10.0** |
| text fields: comb | 988 | **-20.3** | **-20.8** | **-18.9** | **-20.6** | **-42.8** | **-50.5** | **-48.8** | **-20.6** | **-15.7** | +3.3 |
| checkboxes: circle | 3,063 | +0.0 | -4.8 | +0.5 | -3.9 | -7.4 | -5.5 | -13.5 | -6.4 | -0.6 | +2.2 |
| shaded pages | 31,441 | **-2.2** | -0.7 | **-1.7** | **-2.9** | -0.2 | -0.2 | -0.7 | **+2.1** | -1.0 | **-2.5** |
| A4 | 6,297 | **-3.2** | **-4.0** | -2.1 | -2.0 | -0.6 | -1.3 | -0.3 | -1.7 | -3.4 | **-11.5** |

- **Blank space is now mostly the light path's problem**: -10.8 against -0.3 to -4.9 for the VLMs (on 11-06 the VLMs
  looked hit as well; their losses came from fields that had widget borders).
- **Combs are hard for everyone**, the VLMs most (-43 to -50), the light path and detectors about -20. Pages whose
  fields are mostly combs hold under 1,000 key fields, so this is a sharp but small weakness.
- The rest stands: the light path's other soft spots are shading and A4; Azure and Textract depend on box vs
  underline in opposite ways; circles hit the VLMs (few forms, not significant).

**The split, version 2** (`v2/split.json`, `v2/forms.csv` with each form's side and look). Publisher, template,
containment and similar-wording ties as before; now balanced on the look as well (each form's main text field style,
checkbox style, font, paper, shading) besides domain, level and how the PDF was made. 1,811 groups; USCIS and the IRS
group go to train.

| split | forms | validated forms | format groups | publishers | key fields | tuning fields |
|---|---:|---:|---:|---:|---:|---:|
| train | 2,407 | 910 | 1,230 | 1,348 | 70,450 | 27,862 |
| val | 558 | 235 | 300 | 312 | 17,549 | 5,125 |
| test | 511 | 220 | 261 | 274 | 17,188 | 4,199 |

- Text field styles match to 0.2 points on every side (box 36%, underline 28%, table cell 20%, typed underscores
  10%, blank space 1.8%, comb 1.7%); checkbox styles, paper and shading within a few points; level within 2.5.
- Still uneven: rare fonts (Frutiger / Univers 4% of train, under 1% of val and test), form-software PDFs (24% of
  train, 11-13% of val and test: USCIS and the IRS must sit in train), health thin in test (3.1% vs 5.9%), energy
  heavy in val (6.8% vs 2.9%).
- One val / test key page shares its wording with a train page (10 pages in all); listed in `split.json`.

Today's scores on each side (fields found, F1):

| method | all | train | val | test |
|---|---:|---:|---:|---:|
| light | 86.9% | 87.0% | 85.9% | 87.3% |
| FFDNet-L | 91.3% | 91.3% | 89.1% | 93.5% |
| FFDNet-S | 90.8% | 90.6% | 90.0% | 92.5% |
| FFDETR | 79.1% | 79.5% | 77.3% | 79.3% |
| Gemini | 95.4% | 95.1% | 95.4% | 96.9% |
| GPT | 94.2% | 94.1% | 93.3% | 95.4% |
| Claude | 87.9% | 87.8% | 85.7% | 90.9% |
| Azure | 65.1% | 65.2% | 62.1% | 68.0% |
| Nutrient | 86.3% | 86.4% | 84.4% | 87.6% |
| Textract | 65.1% | 65.3% | 64.5% | 64.4% |

Version 1's test side was 4 points harder for the light path; version 2's sides score alike (the light path within a
point of its overall score on all three), and the methods keep their order except light and Nutrient, a third of a
point apart on test.

## How it was measured

- **Publisher**: the URL each blank was downloaded from (3,279 forms), the registry manifests for the hand-built
  library, and for the 251 with neither a subagent read the title and first lines (a few low-confidence: listed in
  `noprov_agency.json`). Publisher = the registrable web domain (revenue.alabama.gov and dmv.alabama.gov are both
  alabama.gov); files on shared hosts (Revize, CivicPlus) take the town's own domain. Level: federal, state, local,
  international (any non-US government), private / other (businesses, schools, non-profits).
- **Same page**: two pages carry the same content when their word sets are close (cosine of rare-word-weighted
  vocabularies 0.6 or higher). Checked by eye at several cuts; the picture hash and the box layout were tried and
  dropped: every dense form page looks alike to them. Only pages with fields and a text layer are compared.
- **Same template**: half or more of the field pages of BOTH forms have a match in the other. **One inside the other**:
  half of one form's field pages are in the other (a W-9 inside a vendor packet).
- **Same kind, similar wording**: the whole form's vocabulary (first four pages) close at 0.45, publishers different.

## By level

Fields = the benchmark's fields (key pages); "distinct" = share of field pages that are not a repeat.

| level | forms | pages | distinct | validated | key pages | key fields | tuning fields |
|---|---:|---:|---:|---:|---:|---:|---:|
| local | 1,430 | 4,734 | 92% | 221 | 373 | 19,090 | 4,845 |
| private / other | 786 | 2,624 | 89% | 253 | 428 | 21,419 | 5,873 |
| state | 567 | 1,801 | 92% | 334 | 404 | 22,948 | 5,939 |
| federal | 485 | 2,437 | 75% | 314 | 332 | 20,969 | 14,151 |
| international | 211 | 1,001 | 89% | 108 | 155 | 7,586 | 3,215 |

Federal is where the repeats are (75% distinct), and it holds 42% of the tuning set's fields (14,151 of 34,023).

## Largest publishers

| publisher | forms | pages | distinct | validated | key fields | tuning fields |
|---|---:|---:|---:|---:|---:|---:|
| irs.gov | 114 | 428 | 71% | 99 | 4,661 | 3,001 |
| uscis.gov | 50 | 500 | 55% | 26 | 2,371 | 4,940 |
| ca.gov (courts, FTB, DMV ...) | 65 | 250 | 92% | 37 | 2,300 | 1,028 |
| texas.gov | 34 | 96 | 90% | 20 | 1,613 | 293 |
| acord.org | 15 | 43 | 86% | 13 | 1,472 | 326 |
| opm.gov | 23 | 105 | 87% | 11 | 1,226 | 305 |
| uscourts.gov | 32 | 150 | 75% | 24 | 759 | 366 |
| gov.uk | 31 | 200 | 90% | 15 | 889 | 872 |
| canada.ca | 29 | 96 | 90% | 27 | 787 | 115 |
| ny.gov | 28 | 116 | 93% | 18 | 842 | 284 |
| cms.gov | 15 | 191 | 62% | 14 | 870 | 2,300 |
| va.gov | 25 | 156 | 76% | 22 | 464 | 85 |

Publishers by number of forms: 1 form 1,473; 2 forms 308; 3-9 forms 117; 10 or more 40 (828 forms between them).
USCIS and CMS hold more tuning fields than key fields: their long forms give many spare pages.

## By format

How the PDF was made (from the PDF's creator / producer):

| made with | forms | pages | validated | key fields | light | FFDNet-L | Gemini |
|---|---:|---:|---:|---:|---:|---:|---:|
| office (Word, Excel, Publisher) | 1,665 | 5,571 | 402 | 34,720 | 88.5% | 93.2% | 96.7% |
| desktop publishing (InDesign, Quark) | 680 | 2,464 | 282 | 22,662 | 85.6% | 90.7% | 93.3% |
| form software (LiveCycle etc.) | 398 | 1,795 | 305 | 17,103 | 86.3% | 87.7% | 94.1% |
| printed to PDF | 367 | 1,216 | 119 | 7,408 | 83.6% | 90.0% | 96.1% |
| Acrobat, origin unknown / unknown | 261 | 1,185 | 87 | 7,878 | 87.2% | 91.4% | 96.1% |
| generated (report engines, web) | 61 | 184 | 23 | 1,393 | 83.0% | 92.5% | 91.5% |
| scan | 51 | 193 | 16 | 873 | 76.1% | 85.5% | 93.9% |

Whether the publisher made it fillable: flat 2,648 forms (47,048 key fields; light 88.4%), AcroForm 527 (32,137;
84.9%), XFA 308 (12,852; 84.8%). Forms built in form software / XFA are the federal ones, and the most repetitive (72%
distinct). Scores are field F1 on the key ("fields found").

Country: US 3,084 forms, Canada 97, Australia 84, UK 54, New Zealand 15, others under 10 each.

## Templates shared across publishers

At the strict cut (same template), 48 groups, 106 forms. The larger ones:

- 5 forms, 5 publishers: one job application template ([walker.la.us](http://localhost:5005/#review/bm__mu_697219468f7a), [colorado.gov](http://localhost:5005/#review/bm__sd_5281066), [jeffersoncountyga.gov](http://localhost:5005/#review/bm__sd_6215428), ...)
- workers' comp first report of injury, the IAIABC form in three states ([la.gov](http://localhost:5005/#review/je__ia_wc_ia_1), [ms.gov](http://localhost:5005/#review/je__iaiabc_ia_1), [utah.gov](http://localhost:5005/#review/je__ut_wc_122))
- the NIRMA job application in three Nebraska counties ([Gosper](http://localhost:5005/#review/bm__mu_7b47952203fa), [Butler](http://localhost:5005/#review/bm__mu_c5aebd86c67b), [Cherry](http://localhost:5005/#review/bm__mu_d7ea32bb1a8a))
- California building permit applications ([Menlo Park](http://localhost:5005/#review/bm__mu_5d9484bc9255), [Woodside](http://localhost:5005/#review/bm__mu_f6c2ac30740b), [Hemet](http://localhost:5005/#review/bm__sd_6433357))
- IRP schedules across state DMVs ([tn.gov](http://localhost:5005/#review/bm__pb_0ba74695dea0), [ms.gov](http://localhost:5005/#review/bm__pb_90af51c1faf5), [sc.gov](http://localhost:5005/#review/bm__pb_e9a8eddf7996), [idaho.gov](http://localhost:5005/#review/bm__pb_edffcf95a45a))
- credit union loan applications on one vendor template ([Vantage Point](http://localhost:5005/#review/bm__sd_4393564), [Parkside](http://localhost:5005/#review/bm__sd_4763200), [Brokaw](http://localhost:5005/#review/bm__sd_6665282))
- state forms re-posted by towns, two each: NY RP-458, MN firearm application, WI EL-131, MA 3ABC, IL PTAX-341 / 343, NJ REG-27, NY absentee ballot, FL homestead, TN county forms, Ohio OPD-206R.

Possible duplicates still listed (nearly every page the same; the rest of the near-identical pairs are sister forms):
[bm__pb_0048f3cb5dda](http://localhost:5005/#review/bm__pb_0048f3cb5dda) and
[bm__pb_23bb23619d53](http://localhost:5005/#review/bm__pb_23bb23619d53) (both Oklahoma 792-1-05);
[bm__sd_8281626](http://localhost:5005/#review/bm__sd_8281626) and
[nov3__pb_7f6e4dc5b85a](http://localhost:5005/#review/nov3__pb_7f6e4dc5b85a) (Barbados immigration);
[bm__mu_11efd24201d2](http://localhost:5005/#review/bm__mu_11efd24201d2) and
[bm__sd_796289](http://localhost:5005/#review/bm__sd_796289) (Ohio OPD-206R, two courts).

## The split by format, version 1 (superseded 2026-11-08 by version 2 above)

**The unit is a format group**, and a group never straddles two splits. Forms join a group when they share a
publisher (all 114 IRS forms are one group), the same template, one form sits inside another, or (a softer tie) they
are the same kind of form in similar wording from different publishers, the last only while the group stays small
(under 1.5% of the fields), so state and federal tax returns do not chain into one block. 1,810 groups.

**Sizes are 70 / 15 / 15 by validated fields** (the key's and the tuning set's). The two groups over 4% of the fields
(the IRS group, 7.4%; USCIS, 5.8%) go to train. The rest were drawn at random 4,000 times; the draw whose val and
test look most like the whole by domain, level and how the PDF was made was kept, then improved one group move at a
time. Forms not validated yet are placed at random in the same proportions, so a form validated later already has a
side. Every form's side is in `runs/inventory/formats/split.json` and the `split` column of `forms.csv`.

| split | forms | validated forms | format groups | publishers | key fields | tuning fields |
|---|---:|---:|---:|---:|---:|---:|
| train | 2,385 | 814 | 1,208 | 1,306 | 62,026 | 26,209 |
| val | 542 | 192 | 306 | 324 | 15,123 | 3,789 |
| test | 556 | 228 | 280 | 308 | 14,888 | 4,025 |

Share of fields by domain (447 forms with no domain took a suggested one for this):

| domain | all | train | val | test |
|---|---:|---:|---:|---:|
| tax | 18.4% | 18.5% | 16.8% | 19.5% |
| finance | 10.9% | 10.8% | 10.9% | 11.2% |
| permits and licensing | 10.7% | 10.7% | 10.6% | 10.7% |
| immigration and travel | 8.0% | 9.7% | 6.7% | 1.6% |
| insurance | 7.7% | 7.3% | 7.6% | 10.1% |
| courts and legal | 6.6% | 7.2% | 6.8% | 3.7% |
| health | 6.0% | 6.1% | 4.2% | 6.9% |
| employment | 5.8% | 5.5% | 5.4% | 7.2% |
| real estate and mortgage | 5.0% | 4.5% | 5.0% | 6.9% |
| transport and vehicles | 4.9% | 4.5% | 6.5% | 5.1% |
| benefits and social services | 4.0% | 4.0% | 3.8% | 4.0% |
| energy and environment | 3.2% | 2.4% | 5.9% | 4.4% |
| civic and records | 3.0% | 3.2% | 3.0% | 2.4% |
| other | 2.4% | 2.5% | 1.5% | 2.7% |
| education | 2.2% | 1.9% | 3.9% | 2.4% |
| government contracting | 1.3% | 1.2% | 1.4% | 1.4% |

By level the three sides match within a point (federal 28%, state 23%, private / other 22%, local 19%,
international 9%). Two gaps follow from USCIS and the IRS being in train: immigration is thin in test (1.6%, from
IRCC, Australia and others), and XFA forms are 22% of train but 6-8% of val and test (office-made forms are 41% of
test against 34% overall).

**Leaks**: 12 val / test pages share their wording with a train page (an embedded W-9, a shared notice); none is a
key page. Listed in `split.json` to leave out of scoring.

**Today's scores on each side** (fields found, F1, key pages only):

| method | all | train | val | test |
|---|---:|---:|---:|---:|
| light | 86.7% | 87.7% | 86.3% | 82.7% |
| FFDNet-L | 91.1% | 91.2% | 92.8% | 88.8% |
| Gemini | 95.2% | 96.0% | 93.1% | 94.1% |

The test side is harder for all three, so that comes from its forms, not from anything seen in training.

**What adopting it would change** (not done): the light path's three models would fit on train pages (key and spare
pages of train forms, about 88,000 fields instead of the tuning set's 34,000), be tuned on val, and be scored on test
(about 15,000 key fields, against 92,000 in today's key). FFDNet was trained on CommonForms, which holds pages of 195
of the test forms (165 in its own train split): its test score should be read alongside the score without those
pages, as in the baselines write-up. A 60 / 20 / 20 version would give test about 20,000 fields if 15,000 is too few.

## Visual style (2026-11-06; numbers superseded 2026-11-08 above: read from blanks without widget borders)

Andrew: "what I meant about format is checkbox size/shape, fonts, font type". Read from each page's drawing and text
layers at the blueprint's boxes, 10,054 pages with fields (`page_styles.csv`): how each checkbox and text field is
drawn, the fonts, type size, line weight, shading, colour, paper size. Checked by eye on the worst pages; two fixes
came from that (form art that is a picture, checkboxes inset in table cells).

**Checkboxes** (106,852): drawn square 67.5% (median 10.4 pt; most 7 to 13 pt), a font glyph like ☐ 17.2%, circle
5.0%, rounded square 0.8%, a table cell 3.3%, an underline 1.0%, nothing printed 4.4%, part of a picture 0.8%.

**Text fields** (275,343): drawn box 26.6%, underline 24.1%, table cell 23.9%, typed underscores 15.2%, nothing
printed (blank space) 7.0%, comb 1.9%, part of a picture 1.0%, shaded area 0.4%.

**Fonts**, by the page's main font, share of fields: Helvetica / Arial 48%, Times 19%, Calibri 12%, Myriad 2%,
Frutiger / Univers 2%, the rest 1% or less each. Serif pages a third. Type size mostly 9 to 11 pt. Paper: letter
90%, A4 7%, legal 2%. A third of the pages have grey shading; 15% use colour.

**Styles are shared, not owned.** Combining font, text field style and checkbox style gives 210 combinations, about
64 in effect; the ten commonest hold 43% of fields, and each of the top twenty is used by 60 to 300 publishers. Only
0.7% of fields are in a combination one publisher alone uses. Adding type size, checkbox size, shading and colour
gives 1,588 finer looks (about 600 in effect), the ten commonest holding only 12%. Big publishers mostly mix styles:
USCIS is the exception (72% Times, drawn boxes, square checkboxes), then canada.ca (61%); the IRS spreads over 19
combinations, ca.gov over 42.

**What is hard** (fields found, F1 on key pages; light / FFDNet-L / Gemini):

| style | key fields | light | FFDNet-L | Gemini |
|---|---:|---:|---:|---:|
| text fields: drawn box | 27,628 | 85.4% | 90.5% | 96.5% |
| text fields: underline | 24,239 | 88.7% | 92.6% | 96.6% |
| text fields: table cell | 21,578 | 88.1% | 91.3% | 95.6% |
| text fields: typed underscores | 9,980 | 90.2% | 93.0% | 95.6% |
| **text fields: nothing printed** | 4,004 | **71.2%** | 85.1% | **84.4%** |
| checkboxes: square | 52,883 | 87.7% | 92.1% | 95.9% |
| checkboxes: font glyph | 11,216 | 88.0% | 93.7% | 96.2% |
| **checkboxes: circle** | 3,063 | 86.9% | **86.5%** | **88.0%** |
| checkboxes: in a table cell | 3,201 | 83.6% | 86.1% | 98.3% |
| shaded pages | 31,554 | 84.6% | 90.5% | 95.1% |
| A4 pages | 6,297 | 83.7% | 87.3% | 94.9% |

Font, serif or not, type size, checkbox size and colour move the scores by a point or two. By how common a page's
whole look is: the commonest looks (6% of fields) score light 89.8%, the very rare ones (19% of fields) 83.7%.

So by look, the library is not dominated by a few templates: the commonest looks are a small share and spread over
hundreds of publishers. The low-information end is the common combinations (Helvetica, underline or box, square
checkbox); the scarce, hard ones are answers in blank space, circle checkboxes, A4 and shaded pages.

## Does style affect every method the same? (2026-11-07; superseded 2026-11-08 above)

No. Ten methods on the 1,690 key pages every method has predicted (the key was rebuilt 2026-11-07 13:45 to 1,951
pages; the new 261 have no predictions yet). Each cell is a method's score on that kind of page minus its own score on
all pages, in points; **bold** when resampling forms says the gap is not noise. Full tables:
`runs/inventory/formats/method_deltas.md`.

| page kind | key fields | light | FFDNet-L | FFDNet-S | FFDETR | Gemini | GPT | Claude | Azure | Nutrient | Textract |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (overall score) | 89,310 | 86.9 | 91.3 | 90.8 | 79.1 | 95.4 | 94.2 | 87.9 | 65.1 | 86.3 | 65.1 |
| text fields: drawn box | 27,550 | **-1.3** | -0.6 | -0.1 | +0.4 | **+1.2** | +1.2 | **+2.1** | **+8.2** | -1.3 | **-14.4** |
| text fields: underline | 24,240 | **+2.0** | **+1.5** | **+1.8** | +0.6 | **+1.4** | **+1.7** | **+1.7** | **-8.4** | **+3.0** | **+14.8** |
| text fields: typed underscores | 9,980 | **+3.3** | **+1.7** | +1.6 | **+2.7** | +0.2 | +1.2 | **-2.3** | **-12.3** | **+4.9** | **+11.4** |
| text fields: blank space | 3,740 | **-13.4** | **-3.6** | **-4.2** | -4.3 | -8.9 | -7.2 | -11.8 | **-8.5** | -4.2 | **+7.1** |
| checkboxes: circle | 3,063 | +0.0 | -4.8 | +0.5 | -3.9 | -7.4 | -5.5 | -13.5 | -6.4 | -0.6 | +2.2 |
| checkboxes: in a table cell | 3,201 | -3.3 | -5.2 | -3.5 | -0.9 | **+2.9** | **+4.3** | +1.3 | **+12.7** | **-19.4** | **-24.1** |
| shaded pages | 31,441 | **-2.2** | -0.7 | **-1.7** | **-2.9** | -0.2 | -0.2 | -0.7 | **+2.1** | -1.0 | **-2.5** |
| A4 | 6,297 | **-3.2** | **-4.0** | -2.1 | -2.0 | -0.6 | -1.3 | -0.3 | -1.7 | -3.4 | **-11.5** |
| legal | 2,438 | -2.0 | -3.1 | -0.3 | **-22.3** | +0.1 | +1.0 | -0.3 | -1.9 | -12.4 | -6.0 |
| type under 8 pt | 13,446 | -1.3 | -1.2 | -1.6 | **-6.6** | +0.7 | +0.4 | -1.2 | -0.2 | **-6.0** | -4.6 |
| checkboxes under 8 pt | 5,847 | +1.6 | +0.4 | +0.1 | **-10.5** | **+1.7** | **+2.4** | -0.6 | +2.0 | +2.3 | **+12.0** |

- **Blank-space answers hurt nearly everyone, the light path most** (-13.4; the VLMs -7 to -12, the detectors -4).
  Textract is the exception: it finds fields from "label: value" text, not from lines.
- **The light path's other soft spots are shading and A4** (-2 to -3); the VLMs do not notice either.
- **The VLMs are the least sensitive to look**, except circle checkboxes (Claude -13.5, Gemini -7.4, GPT -5.5; few
  forms, so not significant) and blank space.
- **The commercial tools depend most on look, in opposite ways**: Azure finds drawn boxes and cells (+8) and misses
  underlines and underscores (-8, -12); Textract the reverse (-14 on boxes, +15 on underlines). Checkboxes in table
  cells sink Nutrient and Textract (-19, -24).
- **The detectors**: FFDETR falls on legal paper (-22), small type (-7) and small checkboxes (-10); FFDNet on A4 (-4).
- Font family moves anyone by a few points at most, Nutrient and Textract the most (both better on Calibri / Times,
  Word-made forms).

So the mix of looks in a test set changes the ranking of methods, not only their scores: a test heavy in underlines
favours Textract over Azure and the reverse for boxes, and the light path's place depends on how many blank-space
answers it holds. The split should keep the mix of looks the same on every side.

## Limits

- Wording finds templates that share words. Two forms built on one visual template with different words are not
  found; the picture hash and box layout could not tell them apart from any other dense page.
- 447 forms had no domain; a subagent suggested one for the split's balance only (`untagged_domains.json`,
  domains.json not touched).
- Publisher by web domain merges a state's agencies (alabama.gov) and splits an agency that uses two domains.
- "Private / other" includes public school districts and universities found through the SafeDocs sets.
