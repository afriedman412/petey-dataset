fold 0: 1 held-out pages no longer in the key (ignored or rebuilt since), left out
fold 2: 2 held-out pages no longer in the key (ignored or rebuilt since), left out
1692 held-out key pages over 5 folds

1. How much of a page's score does each description explain? (out-of-fold R^2, 1647 pages with 10+ fields)

| description | ours | FFDNet-L |
|---|---|---|
| field inventory (kinds x sizes, 49 numbers) | 0.04 | -0.01 |
| look (SSCD, 512 numbers) | -0.10 | -0.12 |
| both | -0.07 | -0.11 |

2. Does an unusual page score lower? Pooled F1 by distance to the nearest training page (quintiles; FFDNet-L never trained on these folds, so its trend is difficulty alone)

**field inventory (Bray-Curtis)**

| distance | pages | ours | FFDNet-L | gap |
|---|---|---|---|---|
| 0.00-0.11 | 343 | 94.8 | 91.5 | +3.3 |
| 0.11-0.14 | 376 | 95.7 | 93.5 | +2.1 |
| 0.14-0.18 | 351 | 93.8 | 92.3 | +1.5 |
| 0.18-0.22 | 357 | 92.8 | 89.9 | +2.8 |
| 0.22-0.78 | 342 | 91.6 | 90.2 | +1.4 |

**look (1 - SSCD cosine)**

| distance | pages | ours | FFDNet-L | gap |
|---|---|---|---|---|
| -0.00-0.41 | 340 | 93.7 | 93.2 | +0.5 |
| 0.41-0.45 | 339 | 94.8 | 92.0 | +2.8 |
| 0.45-0.48 | 338 | 94.2 | 91.3 | +2.9 |
| 0.48-0.51 | 338 | 93.6 | 91.8 | +1.8 |
| 0.51-0.65 | 339 | 92.6 | 89.8 | +2.8 |

**wording (1 - TF-IDF cosine)**

| distance | pages | ours | FFDNet-L | gap |
|---|---|---|---|---|
| 0.00-0.78 | 339 | 91.6 | 89.1 | +2.6 |
| 0.78-0.83 | 338 | 93.8 | 92.3 | +1.5 |
| 0.83-0.86 | 338 | 93.5 | 91.3 | +2.2 |
| 0.86-0.88 | 338 | 95.1 | 91.8 | +3.4 |
| 0.88-0.95 | 339 | 95.1 | 93.6 | +1.5 |

