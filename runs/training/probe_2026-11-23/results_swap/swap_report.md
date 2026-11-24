# Position test report

F1 on the test pages: halves swapped (tb: top/bottom, lr: left/right) vs the untouched page and the control (saved again, nothing moved), on the same pages each time.

| detector | swap | pages | untouched | control | swapped | P untouched | P swapped | R untouched | R swapped |
|---|---|---|---|---|---|---|---|---|---|
| ours_s1 | tb | 1058 | 89.0% | 89.0% | 88.3% | 89.9% | 89.5% | 88.0% | 87.1% |
| ours_s1 | lr | 464 | 85.6% | 85.6% | 84.1% | 83.2% | 80.2% | 88.2% | 88.5% |
| ffdetr | tb | 1058 | 87.4% | 87.3% | 87.3% | 87.5% | 87.1% | 87.3% | 87.5% |
| ffdetr | lr | 464 | 80.1% | 80.1% | 79.0% | 75.6% | 75.1% | 85.2% | 83.3% |
| ffdnet | tb | 1058 | 86.7% | 85.9% | 84.0% | 90.0% | 89.4% | 83.5% | 79.3% |
| ffdnet | lr | 464 | 82.5% | 81.5% | 81.8% | 84.6% | 82.2% | 80.4% | 81.5% |

Pages with a clean seam: tb 1058, lr 467 of 1067.
