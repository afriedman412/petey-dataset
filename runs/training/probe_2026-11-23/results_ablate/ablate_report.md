# Text ablation report

F1 on the test pages (fields found); each detector at one cut for every version.

| detector | cut | orig | helv | cour | scramble | blank |
|---|---|---|---|---|---|---|
| ours_s1 | 0.50 | 89.1% | 88.8% | 88.9% | 88.7% | 79.7% |
| ffdetr | 0.40 * | 87.6% | 87.6% | 88.6% | 87.6% | 72.2% |
| ffdnet | 0.30 | 86.7% | 85.8% | 85.9% | 85.5% | 70.4% |

\* cut picked on the untouched test pages (no val predictions here).

Recall (share of key values found):

| detector | orig | helv | cour | scramble | blank |
|---|---|---|---|---|---|
| ours_s1 | 88.0% | 87.5% | 87.6% | 87.3% | 85.6% |
| ffdetr | 87.4% | 87.2% | 88.3% | 87.2% | 73.3% |
| ffdnet | 83.5% | 82.0% | 82.3% | 81.5% | 68.2% |

F1 on the 52 test pages CommonForms trained on (seen) vs the other 1015 (unseen):

| detector | pages | orig | helv | cour | scramble | blank |
|---|---|---|---|---|---|---|
| ours_s1 | seen | 88.9% | 88.0% | 88.8% | 88.1% | 85.0% |
| ours_s1 | unseen | 89.1% | 88.9% | 88.9% | 88.8% | 79.4% |
| ffdetr | seen | 88.0% | 87.2% | 89.9% | 86.8% | 70.9% |
| ffdetr | unseen | 87.6% | 87.6% | 88.5% | 87.7% | 72.2% |
| ffdnet | seen | 90.3% | 88.0% | 89.7% | 88.7% | 75.4% |
| ffdnet | unseen | 86.5% | 85.6% | 85.7% | 85.3% | 70.1% |

Key values found on the untouched page and lost in each version (kind / open line or drawn):

- ours_s1 helv: choice/drawn 99, printed/drawn 1, printed/open 8, text/drawn 171, text/open 197
- ours_s1 cour: choice/drawn 61, printed/drawn 1, printed/open 8, text/drawn 208, text/open 386
- ours_s1 scramble: choice/drawn 125, printed/drawn 2, printed/open 11, text/drawn 208, text/open 316
- ours_s1 blank: choice/drawn 90, printed/drawn 13, printed/open 16, text/drawn 427, text/open 1189
- ffdetr helv: choice/drawn 171, printed/drawn 4, printed/open 30, text/drawn 110, text/open 137
- ffdetr cour: choice/drawn 169, printed/drawn 7, printed/open 29, text/drawn 191, text/open 269
- ffdetr scramble: choice/drawn 299, printed/drawn 3, printed/open 13, text/drawn 139, text/open 216
- ffdetr blank: choice/drawn 2382, printed/drawn 42, printed/open 30, text/drawn 1787, text/open 1862
- ffdnet helv: choice/drawn 272, printed/drawn 16, printed/open 21, text/drawn 265, text/open 367
- ffdnet cour: choice/drawn 467, printed/drawn 13, printed/open 21, text/drawn 511, text/open 689
- ffdnet scramble: choice/drawn 375, printed/drawn 10, printed/open 24, text/drawn 361, text/open 461
- ffdnet blank: choice/drawn 1283, printed/drawn 36, printed/open 109, text/drawn 2289, text/open 2892
