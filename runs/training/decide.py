"""Step 1 of docs/PLAN_TRAINING_RUN_2026-11-09.md (petey repo), the decisions: which scraped pages train, from
screen.py's facts (runs/training/screen/pages.jsonl). Writes runs/training/screen/decide.json:

    {"kept": [[src, url_id, page], ...], "negatives": [[src, url_id, page], ...],
     "forms": {url_id: {"drop": reason | null, ...}}, "page_drops": {reason: n}, "params": {...}}

Tests, in order (a form or page fails on the first; every test is also counted on its own). The junk review (2026-11-08)
showed junk and near-emptiness are local: 124 two-point boxes on one form, pages 2 and 4 missing 54 fields on another.
So: text slivers (under 4 pt on the smaller side and over three times as long; small checkboxes stay, Andrew
2026-11-09) are left out at export, near-empty is judged a page at a time, and no form-level junk test (text boxes with printed words through them are mostly captions printed inside the box).

    near-empty      the page's publisher boxes cover under COVER_MIN of its empty printed answer places (lines and
                    cells with no printed word in them), CAND_MIN or more uncovered, and the uncovered places are at
                    least UNCOVERED_SHARE of the page's boxes (a 190-box page is not near-empty for 10 open lines)
    duplicates      NOT dropped (Andrew, 2026-11-09: "lets not stress duplicates, or not beyond a cursory look"): a
                    few thousand repeated templates cost some GPU time, no more. Counted for the record: the same form
                    posted by several sites, pages match by text (IDF cosine >= PAGE_T, the inventory's
                    rule, formats/v2/build.py) or by field layout (Andrew, 2026-11-09: "pages with identical
                    structure, all boxes in the same place, even if not exactly identical text": box occupancy on the
                    inventory's 24 x 32 grid at cosine >= LAYOUT_T, box counts within LAYOUT_N, LAYOUT_MIN boxes or
                    more), at least FAM_COVER of both forms' field pages match, the forms have the same number of
                    field pages within PAGES_NEAR and box totals within BOXES_NEAR. No chaining (a first run chained 682 unrelated forms through shared
                    pages): forms are taken most boxes first, and one is a duplicate only when it matches a form
                    already kept, which is the one that stays
    leaks val/test  a page matching (text or layout) a val or test page of the split (formats/v2/split.json): the
                    page goes
    rotated         /Rotate set, or most text lines not left to right
    non-English     fewer than STOP_MIN of the page's words are common English words (pages with words)
    no fields       pages without a publisher box: 1 in NEG_KEEP kept as negatives (decision 8), the rest left out

--calibrate: per page on the forms Andrew reviewed, the fields he added against the page's empty-place coverage
(the near-empty pages are the ones he added many fields to), nothing written.
Run from petey-dataset: venv/bin/python runs/training/decide.py [--calibrate]
"""
import argparse, collections, json, random, sys, time
from pathlib import Path

import numpy as np
from scipy import sparse

SP = Path(__file__).parent
DS = SP.parents[1]
SCREEN = SP / "screen"
INV = DS / "runs" / "inventory"
PAGE_T = 0.6
LAYOUT_T = 0.9
LAYOUT_N = 0.15
LAYOUT_MIN = 10
PAGES_NEAR = 1
UNCOVERED_SHARE = 0.4
BOXES_NEAR = 0.3
UNCOVERED_SHARE = 0.4
GX, GY = 24, 32
FAM_COVER = 0.5
MIN_WORDS = 30
COVER_MIN = 0.3
CAND_MIN = 8
STOP_MIN = 0.08
NEG_KEEP = 4
SEED = 11

BAD = {"wg_8ff31eae3895": "junk", "wp_326690": "junk", "wp_3856431": "not a form",
       "wg_97dbd9209a03": "near-empty", "wg_68bcb8bbf351": "near-empty", "wp_4926570": "near-empty"}


def sliver(r):
    """export.py's rule: a text box under 4 pt on the smaller side and more than three times as long."""
    w, h = r[2] - r[0], r[3] - r[1]
    return min(w, h) < 4 and max(w, h) > 3 * max(min(w, h), 0.1)


def near_empty(p):
    unc = p["n_cand_empty"] - p["n_cov_empty"]
    return (p["n_cand_empty"] > 0 and p["n_cov_empty"] / p["n_cand_empty"] < COVER_MIN and unc >= CAND_MIN
            and unc >= UNCOVERED_SHARE * p["n_pub"])


def near_empty(p):
    unc = p["n_cand_empty"] - p["n_cov_empty"]
    return (p["n_cand_empty"] > 0 and p["n_cov_empty"] / p["n_cand_empty"] < COVER_MIN and unc >= CAND_MIN
            and unc >= UNCOVERED_SHARE * p["n_pub"])


def rows():
    out = []
    for l in (SCREEN / "pages.jsonl").open():
        r = json.loads(l)
        if "error" not in r:
            out.append(r)
    return out


def form_stats(r):
    pages = r["pages"]
    n_text = sum(p["n_text"] for p in pages); n_on = sum(p["n_on_text"] for p in pages)
    n_cand = sum(p["n_cand"] for p in pages); n_cov = sum(p["n_cov"] for p in pages)
    return {"n_pub": sum(p["n_pub"] for p in pages), "n_text": n_text, "on_text": n_on / n_text if n_text else 0.0,
            "n_cand": n_cand, "cover": n_cov / n_cand if n_cand else None}


def reviewed_pages():
    """Per reviewed page (url_id, page) -> (added, removed): Andrew's saved blueprint against the publisher's boxes.
    Needs the petey repo on the path (safedocs_stage) and the dataset."""
    sys.path.insert(0, str(DS.parent / "petey" / "acquisition")); sys.path.insert(0, str(DS.parent / "petey"))
    import petey_dataset as D
    import safedocs_stage as ST
    acq = D.RUNS / "acquisition"
    staged = {json.loads(l)["url_id"]: json.loads(l) for l in (acq / "wild_staged.jsonl").open()}
    fname = {}
    for src in ("wild_gov", "wild_private"):
        for l in (acq / src / "fetched.jsonl").open():
            r = json.loads(l)
            if r.get("kept"):
                fname[(src, r["url_id"])] = r["file_name"]
    pf = {p["form"].split("__", 1)[1]: p for p in json.load((INV / "wild_review/per_form.json").open())}
    paths = D.blueprint_paths()

    def ov(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        m = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        return ix * iy / m if m > 0 else 0
    out = {}
    for uid, st in staged.items():
        src = st["source"]; stem = ("wg_" if src == "wild_gov" else "wp_") + uid
        bid = ("wild__" if src == "wild_gov" else "safe__") + stem
        p = pf.get(stem)
        if not p or p["status"] != "structure validated" or bid not in paths:
            continue
        boxes, _ = ST.widget_boxes(acq / src / "pdf" / st["sector"] / fname[(src, uid)], [])
        bp = D.load(paths[bid])
        final = collections.defaultdict(list)
        for n, spec in (bp.get("fields") or {}).items():
            if isinstance(spec, dict):
                for w in D.widgets(spec):
                    if w.get("rect"):
                        final[w["page"]].append([float(c) for c in w["rect"]])
        pages = {b["page"] for b in boxes} | set(final)
        for pg in pages:
            pub = [b["rect"] for b in boxes if b["page"] == pg]
            added = sum(1 for f in final[pg] if not any(ov(f, b) >= 0.5 for b in pub))
            removed = sum(1 for b in pub if not any(ov(f, b) >= 0.5 for f in final[pg]))
            out[(uid, pg)] = (added, removed, len(pub))
    return out


def calibrate(R):
    rp = reviewed_pages()
    byid = {r["url_id"]: r for r in R}
    rows_ = []
    for (uid, pg), (added, removed, npub) in rp.items():
        r = byid.get(uid)
        if not r or pg > len(r["pages"]):
            continue
        p = r["pages"][pg - 1]
        cov = p["n_cov_empty"] / p["n_cand_empty"] if p["n_cand_empty"] else None
        sl = sum(1 for pg_, rect, kind in r.get("pub", []) if pg_ == pg and kind == "text" and sliver(rect))
        rows_.append((uid, pg, added, removed, npub, p["n_cand_empty"], cov, sl))
    print(f"{len(rows_)} reviewed pages. Pages Andrew added 8+ fields to:")
    print(f"{'form':16s} {'pg':>2s} {'added':>5s} {'removed':>7s} {'pub':>4s} {'empty places':>12s} {'cover':>6s}")
    for x in sorted(rows_, key=lambda x: -x[2]):
        if x[2] >= 8:
            print(f"{x[0]:16s} {x[1]:2d} {x[2]:5d} {x[3]:7d} {x[4]:4d} {x[5]:12d} {x[6] if x[6] is not None else -1:6.2f}")
    quiet = [x for x in rows_ if x[2] < 3 and x[4] > 0 and x[5] >= CAND_MIN]
    covs = [x[6] for x in quiet]
    print(f"\n{len(quiet)} pages with under 3 fields added, {CAND_MIN}+ empty places: cover percentiles 5/10/25/50 "
          f"{np.percentile(covs, [5, 10, 25, 50]).round(2)}; under {COVER_MIN}: {sum(c < COVER_MIN for c in covs)}")
    hit = [x for x in rows_ if near_empty(byid[x[0]]["pages"][x[1] - 1])]
    print(f"the test ({CAND_MIN}+ uncovered empty places, cover < {COVER_MIN}, uncovered >= {UNCOVERED_SHARE} of the boxes) flags {len(hit)} pages: added counts "
          f"{sorted((x[2] for x in hit), reverse=True)}")
    print("slivers on reviewed pages:", sum(x[7] for x in rows_), "removed boxes in all:", sum(x[3] for x in rows_))


def _grid(boxes, w, h):
    g = np.zeros(GX * GY, np.float32)
    for x0, y0, x1, y1 in boxes:
        cx0, cx1 = max(0, int(x0 / w * GX)), min(GX - 1, int(x1 / w * GX))
        cy0, cy1 = max(0, int(y0 / h * GY)), min(GY - 1, int(y1 / h * GY))
        for cy in range(cy0, cy1 + 1):
            g[cy * GX + cx0: cy * GX + cx1 + 1] = 1
    return g


def page_vectors(R):
    """For the scraped pages and the split's val / test pages: text vectors X (IDF-weighted, unit, pages with
    MIN_WORDS words and a field), layout vectors G (box occupancy grid, unit, pages with LAYOUT_MIN boxes), box counts,
    info[i] = (kind, form, page) where kind is 'wild' or 'val' / 'test'."""
    docs, grids, counts, info = [], [], [], []
    for r in R:
        pub = collections.defaultdict(list)
        for pg, rect, _ in r.get("pub", []):
            pub[pg].append(rect)
        for p in r["pages"]:
            if p["n_pub"] == 0:
                continue
            docs.append(p["vocab"] if p["n_words"] >= MIN_WORDS else [])
            grids.append(_grid(pub[p["page"]], p["w"], p["h"]) if p["n_pub"] >= LAYOUT_MIN else np.zeros(GX * GY, np.float32))
            counts.append(p["n_pub"]); info.append(("wild", r["url_id"], p["page"]))
    split = json.load((INV / "formats/v2/split.json").open())["split"]
    F = json.load((INV / "formats/v2/forms.json").open())
    blank2form = {f["blank"]: bid for bid, f in F.items()}
    boxes_on = collections.defaultdict(list)
    for bid, f in F.items():
        for pg, rect, _ in f["boxes"]:
            boxes_on[(bid, pg)].append(rect)
    for ln in (INV / "formats/v2/blanks.jsonl").open():
        b = json.loads(ln)
        bid = blank2form.get(b["blank"])
        if not bid or split.get(bid) not in ("val", "test"):
            continue
        for pg in b.get("pages", []):
            bx = boxes_on[(bid, pg["page"])]
            if not bx:
                continue
            docs.append(pg.get("vocab", []) if pg.get("n_words", 0) >= MIN_WORDS else [])
            grids.append(_grid(bx, pg["w"] or 612, pg["h"] or 792) if len(bx) >= LAYOUT_MIN else np.zeros(GX * GY, np.float32))
            counts.append(len(bx)); info.append((split[bid], bid, pg["page"]))
    widx, rr, cc = {}, [], []
    for i, voc in enumerate(docs):
        for w in voc:
            if len(w) < 2 or w.isdigit():
                continue
            j = widx.setdefault(w, len(widx))
            rr.append(i); cc.append(j)
    N = len(docs)
    X = sparse.csr_matrix((np.ones(len(rr), np.float32), (rr, cc)), shape=(N, len(widx)))
    df = np.asarray(X.sum(0)).ravel()
    X = X @ sparse.diags(np.log(N / np.maximum(df, 1)).astype(np.float32))
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()) + 1e-9
    G = np.array(grids, np.float32)
    G /= (np.linalg.norm(G, axis=1) + 1e-9)[:, None]
    return (sparse.diags(1 / norm) @ X).tocsr(), G, np.array(counts), info


def matches(X, G, counts, info):
    """Pairs (i, j, how) with i < j matching by text (cosine >= PAGE_T) or layout (cosine >= LAYOUT_T and box counts
    within LAYOUT_N), in blocks."""
    N = X.shape[0]; XT = X.T.tocsc(); out = {}
    for s in range(0, N, 1500):
        S = (X[s:s + 1500] @ XT).tocoo()
        m = (S.data >= PAGE_T) & (S.row + s < S.col)
        for i, j in zip((S.row[m] + s).tolist(), S.col[m].tolist()):
            out[(i, j)] = "text"
        L = G[s:s + 1500] @ G.T
        ii, jj = np.nonzero(L >= LAYOUT_T)
        ii = ii + s
        keep = (ii < jj) & (np.abs(counts[ii] - counts[jj]) <= LAYOUT_N * np.maximum(counts[ii], counts[jj]))
        for i, j in zip(ii[keep].tolist(), jj[keep].tolist()):
            out[(i, j)] = "both" if (i, j) in out else "layout"
    return [(i, j, how) for (i, j), how in out.items()]


def main(a):
    R = rows()
    print(len(R), "forms,", sum(len(r["pages"]) for r in R), "pages")
    if a.calibrate:
        return calibrate(R)
    t = time.time()
    forms = {}
    for r in R:
        s = form_stats(r)
        forms[r["url_id"]] = {"src": r["src"], "sector": r["sector"], "site": r["site"], "drop": None, **s,
                              "pages": len(r["pages"]),
                              "slivers": sum(1 for _, rect, kind in r.get("pub", []) if kind == "text" and sliver(rect))}
    print("sliver boxes (left out at export):", sum(f["slivers"] for f in forms.values()), "on",
          sum(1 for f in forms.values() if f["slivers"]), "forms")
    X, G, counts, info = page_vectors(R)
    print(len(info), "pages with fields (incl. val/test),", X.shape[1], "words", f"{time.time() - t:.0f}s")
    pairs = matches(X, G, counts, info)
    how = collections.Counter(h for _, _, h in pairs)
    print(len(pairs), "page pairs:", dict(how), f"(text cosine >= {PAGE_T}, layout cosine >= {LAYOUT_T}) {time.time() - t:.0f}s")
    # leakage: a scraped page matching a val / test page
    leaky, leak_how = set(), collections.Counter()
    for i, j, how_ in pairs:
        a_, b_ = info[i], info[j]
        if a_[0] == "wild" and b_[0] != "wild":
            leaky.add((a_[1], a_[2])); leak_how[how_] += 1
        elif b_[0] == "wild" and a_[0] != "wild":
            leaky.add((b_[1], b_[2])); leak_how[how_] += 1
    print("leaky pages", len(leaky), "matched by", dict(leak_how))
    # duplicates among the scraped forms (form level)
    ntext = collections.Counter(x[1] for x in info if x[0] == "wild")
    linked = collections.defaultdict(set); link_how = collections.defaultdict(set)
    for i, j, how_ in pairs:
        a_, b_ = info[i], info[j]
        if a_[0] == "wild" and b_[0] == "wild" and a_[1] != b_[1]:
            linked[(a_[1], b_[1])].add(a_[2]); linked[(b_[1], a_[1])].add(b_[2])
            link_how[(min(a_[1], b_[1]), max(a_[1], b_[1]))].add(how_)
    adj = collections.defaultdict(dict); joined_how = collections.Counter()
    for (u, v), pg in linked.items():
        if u < v and len(pg) >= FAM_COVER * ntext[u] and len(linked[(v, u)]) >= FAM_COVER * ntext[v] \
                and abs(ntext[u] - ntext[v]) <= PAGES_NEAR \
                and abs(forms[u]["n_pub"] - forms[v]["n_pub"]) <= BOXES_NEAR * max(forms[u]["n_pub"], forms[v]["n_pub"]):
            hs = link_how[(u, v)]
            how_ = "layout only" if hs == {"layout"} else "text only" if hs == {"text"} else "text and layout"
            adj[u][v] = adj[v][u] = how_; joined_how[how_] += 1
    print("form pairs that match:", dict(joined_how))
    rep, ndup, dup_how = {}, 0, collections.Counter()
    for u in sorted(forms, key=lambda u: (-forms[u]["n_pub"], -forms[u]["pages"], u)):
        kept_match = [v for v in adj[u] if v in rep and rep[v] == v]
        if kept_match:
            k = max(kept_match, key=lambda v: forms[v]["n_pub"])
            rep[u] = k; forms[u]["dup_group"] = k; forms[k]["dup_group"] = k
            ndup += 1; dup_how[adj[u][k]] += 1          # counted, not dropped
        else:
            rep[u] = u
    groups = collections.defaultdict(list)
    for u, k in rep.items():
        groups[k].append(u)
    print("forms with an earlier copy, by match kind:", dict(dup_how))
    print("duplicate groups:", sum(1 for g in groups.values() if len(g) > 1), "forms with an earlier copy (kept anyway):", ndup)
    # pages
    rng = random.Random(SEED)
    kept, negs, pd = [], [], collections.Counter()
    for r in R:
        f = forms[r["url_id"]]
        if f["drop"]:
            pd["form dropped"] += len(r["pages"]); continue
        for p in r["pages"]:
            if near_empty(p):
                pd["near-empty"] += 1; f.setdefault("near_empty_pages", []).append(p["page"]); continue
            if (r["url_id"], p["page"]) in leaky:
                pd["leaks val/test"] += 1; f.setdefault("leaky_pages", []).append(p["page"]); continue
            if p["rot"] or (p["vert_share"] is not None and p["vert_share"] > 0.5):
                pd["rotated"] += 1; continue
            if p["n_words"] >= 40 and p["stop_share"] is not None and p["stop_share"] < STOP_MIN:
                pd["non-English"] += 1; continue
            if p["n_pub"] == 0:
                if rng.randrange(NEG_KEEP) == 0:
                    negs.append([r["src"], r["url_id"], p["page"]]); pd["no fields, kept as negative"] += 1
                else:
                    pd["no fields, left out"] += 1
                continue
            kept.append([r["src"], r["url_id"], p["page"]])
    print("page drops:", dict(pd))
    print("kept", len(kept), "pages with fields,", sum(1 for _ in negs), "negatives,",
          len({k[1] for k in kept}), "forms", f"{time.time() - t:.0f}s")
    kept_set = set(map(tuple, kept))
    print("fields on kept pages:", sum(p["n_pub"] for r in R for p in r["pages"] if (r["src"], r["url_id"], p["page"]) in kept_set))
    json.dump({"made": time.strftime("%Y-%m-%d"), "kept": kept, "negatives": negs, "forms": forms, "page_drops": pd,
               "form_drops": {}, "duplicates_counted": ndup, "params": {k: globals()[k] for k in ("PAGE_T", "LAYOUT_T", "LAYOUT_N", "LAYOUT_MIN", "PAGES_NEAR", "BOXES_NEAR", "UNCOVERED_SHARE", "FAM_COVER", "MIN_WORDS", "COVER_MIN", "CAND_MIN", "STOP_MIN", "NEG_KEEP", "SEED")},
               "leak_how": dict(leak_how), "joined_how": dict(joined_how), "dup_how": dict(dup_how)},
              (SCREEN / "decide.json").open("w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--calibrate", action="store_true")
    main(ap.parse_args())
