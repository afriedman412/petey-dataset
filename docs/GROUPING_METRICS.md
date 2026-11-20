# Grouping metrics

How the benchmark scores checkbox groups (boxes that answer one question). Agreed with Andrew 2026-11-20; the code is
`petey_dataset/benchmark/score.py`. Text groups (a date in three boxes) are not scored here: the key tags them only
where the Groups tab was used, and one value can be drawn several right ways. They keep their own "splits combined"
line as information.

The measures are the standard ones for scoring clusters (coreference, entity resolution), so they can be cited by name.
Each has a known blind spot; we report two of them and keep two older ones for continuity.

## The measures

| measure | how it is calculated | what it measures | pros | cons |
|---|---|---|---|---|
| **B-cubed F1** (headline; Bagga & Baldwin 1998) | Per box. Recall: the share of the box's key group that ended up in its found group. Precision: the share of its found group that belongs to its key group. Averaged over the boxes in key groups (recall) and in found groups (precision). | How well each box landed with the right companions. | Standard; recommended by Amigó et al. (2009) as the one measure meeting all their formal checks. Every box counts once, so a group counts in step with its size. A wrongly merged question costs heavily. | A group split into even pieces gets little credit: 12 boxes found as three groups of 4 is 33% recall. |
| **Joins (MUC F1)** (Vilain et al. 1995) | A group of n boxes needs n - 1 joins. Recall: the joins we made, `(n - pieces it fell into) / (n - 1)`, summed over key groups. Precision: the same over our groups, cut by the key's groups. | Review effort: each missing join is one merge on the review page, each wrong join one split. | Matches the review page's unit of work. Generous to near misses: three groups of 4 out of 12 is 82%. | Lenient on wrong merges: two 6-box questions merged into one still scores 91% precision. Blind to how a group is split: 11 + 1 scores the same as 6 + 6. |
| **Exact groups** | Recall: key groups rebuilt exactly (every box in one found group holding nothing else). Precision: found groups that are exactly a key group. | Questions that came out right with no fixing. | Plain meaning. | All or nothing: one stray box loses the whole group. |
| **Pairs F1** (kept for continuity; older score) | Every two boxes in a group: right if both sides group them, else a false find or a miss. | Same as before 2026-11-20, so older numbers compare. | Comparable with past results. | Grows with the square of group size: 87 groups of ten or more boxes held 64% of all pairs, so a few big lists decide it. |

## Two readings of each

- **Boxes found:** only the key's checkboxes the system found as checkboxes, and the system's boxes that match them.
  It scores the joining alone; boxes the detector missed or invented are left out.
- **With finding:** every key checkbox, with a missed box counted as left alone. The system's checkboxes that match
  nothing are counted too, so grouping a junk box costs precision. This is what a user gets.

The gap between the two shows whether grouping is held back by the detector or by the joining.

## Breakdowns (boxes found)

- **By group size** (2, 3-5, 6-9, 10+ boxes): B-cubed recall by the key group's size, precision by the found group's.
- **Joins by distance:** each key group's joins are the shortest links that tie it together (its minimum spanning
  tree). Each join's distance is the gap between the two boxes, in checkbox heights (the mean of the two boxes'
  shorter sides): under 1, 1-3, 3-10, 10 or more. Per band: the share of joins made (both ends found), and the band's
  share of all key joins. Shows whether a system only gets the adjacent, easy joins.
- **Proximity misleads:** boxes in a key group whose nearest checkbox belongs to a different question (or to none).
  A pure proximity rule gets these wrong. B-cubed over just these boxes, and their share of all grouped boxes.

Both distance breakdowns depend on the key alone, so every system is scored on the same joins and boxes, and they say
how much of the key is the hard kind.
