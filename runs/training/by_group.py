"""Fields-found F1 by publisher (org) and domain, publisher-weighted, with form-resampled confidence intervals.
Main set: the k-fold's held-out key pages (each page scored by the fold model that never saw its form), on the pages
every method predicted. Second set: the single split's test pages (rfdetr_ours_1120). Read-only."""
import collections, csv, json, random, sys
from pathlib import Path

DS = Path("/Users/user/Documents/code/petey-dataset")
sys.path.insert(0, str(DS))
import petey_dataset as D
from petey_dataset.benchmark.score import score_page

PRED = D.BENCHMARK / "predictions"
meta = {r["id"]: r for r in csv.DictReader((D.RUNS / "inventory/formats/v2/forms.csv").open())}
folds = json.load((D.RUNS / "training/v1/folds.json").open())
BASE = ["ffdnet_l", "gemini-4-argon", "gpt-6.1-sol", "light"]
NAMES = {"ours": "ours (k-fold)", "ours_split": "ours (single split)", "ffdnet_l": "FFDNet-L", "gemini-4-argon": "Gemini",
         "gpt-6.1-sol": "GPT", "light": "light path"}


def counts(pages_src):
    """{page: {method: Counter}} for pages where every method has a prediction."""
    out = {}
    for pid, src in pages_src.items():
        key = json.load((D.KEY / f"{pid}.json").open())
        row = {}
        for m, f in [("ours" if "fold" in src.parent.name else "ours_split", src)] + [(b, PRED / b / f"{pid}.json") for b in BASE]:
            if not f.exists():
                break
            c = score_page(key, json.load(f.open()))
            row[m] = (c["found_hit"], c["found_found"], c["found_key"])
        else:
            out[pid] = row
    return out


def f1(h, f, k):
    p = h / f if f else 0; r = h / k if k else 0
    return 2 * p * r / (p + r) if p + r else 0


def pooled(rows, m):
    h = f = k = 0
    for r in rows:
        a, b, c = r[m]; h += a; f += b; k += c
    return f1(h, f, k)


def weighted(rows_by, m):
    """Mean of per-group pooled F1: each group (publisher) counts once."""
    v = [pooled(rs, m) for rs in rows_by.values()]
    return sum(v) / len(v)


def report(title, C):
    pages = list(C)
    form = {p: p.rsplit("__p", 1)[0] for p in pages}
    org = {p: (meta.get(form[p], {}).get("org") or form[p]) for p in pages}
    dom = {p: (meta.get(form[p], {}).get("domain") or "unknown") for p in pages}
    methods = list(next(iter(C.values())).keys())
    by_org = collections.defaultdict(list); by_form = collections.defaultdict(list); by_dom = collections.defaultdict(list)
    for p in pages:
        by_org[org[p]].append(C[p]); by_form[form[p]].append(C[p]); by_dom[dom[p]].append(C[p])
    keyf = collections.Counter({o: sum(r[methods[0]][2] for r in rs) for o, rs in by_org.items()})
    tot = sum(keyf.values())
    print(f"\n## {title}\n\n{len(pages)} pages, {len(by_form)} forms, {len(by_org)} publishers, {tot} key fields. "
          f"Biggest publisher {keyf.most_common(1)[0][1] / tot:.1%} of fields, top 10 {sum(v for _, v in keyf.most_common(10)) / tot:.1%}.\n")
    # bootstrap over forms
    rng = random.Random(3); forms = list(by_form); B = 1000
    boot = {m: [] for m in methods}; diff = {m: [] for m in methods}
    for _ in range(B):
        rs = [r for f in (rng.choice(forms) for _ in forms) for r in by_form[f]]
        ref = pooled(rs, "ffdnet_l")
        for m in methods:
            v = pooled(rs, m); boot[m].append(v); diff[m].append(v - ref)
    ci = lambda x: (sorted(x)[int(.025 * B)], sorted(x)[int(.975 * B)])
    print("| method | pooled F1 | 95% interval (forms resampled) | publisher-weighted | form-weighted | vs FFDNet-L (95% interval) |")
    print("|---|---|---|---|---|---|")
    for m in methods:
        lo, hi = ci(boot[m]); dlo, dhi = ci(diff[m])
        d = "" if m == "ffdnet_l" else f"{pooled(C.values(), m) - pooled(C.values(), 'ffdnet_l'):+.1f} ({dlo * 100:+.1f} to {dhi * 100:+.1f})"
        print(f"| {NAMES[m]} | {pooled(C.values(), m) * 100:.1f} | {lo * 100:.1f}–{hi * 100:.1f} | {weighted(by_org, m) * 100:.1f} | "
              f"{weighted(by_form, m) * 100:.1f} | {d.replace('+0.', '+0.') if d else '—'} |".replace(f"{pooled(C.values(), m) - pooled(C.values(), 'ffdnet_l'):+.1f}", f"{(pooled(C.values(), m) - pooled(C.values(), 'ffdnet_l')) * 100:+.1f}"))
    print("\n| domain | pages | key fields | " + " | ".join(NAMES[m] for m in methods) + " |")
    print("|---|---|---|" + "---|" * len(methods))
    for d_, rs in sorted(by_dom.items(), key=lambda kv: -sum(r[methods[0]][2] for r in kv[1])):
        kf = sum(r[methods[0]][2] for r in rs)
        if kf < 500:
            continue
        print(f"| {d_} | {len(rs)} | {kf} | " + " | ".join(f"{pooled(rs, m) * 100:.1f}" for m in methods) + " |")
    small = [d_ for d_, rs in by_dom.items() if sum(r[methods[0]][2] for r in rs) < 500]
    print(f"\n({len(small)} smaller domains under 500 key fields left out of the table: {', '.join(sorted(small))})")


if __name__ == "__main__":
    kf = {}
    for k, f in folds.items():
        for pid in f["test_pids"]:
            src = PRED / f"rfdetr_fold{k}" / f"{pid}.json"
            if src.exists():
                kf[pid] = src
    report("k-fold: every key page, scored by the fold that never saw its form", counts(kf))
    split = {p.stem: p for p in (PRED / "rfdetr_ours_1120").glob("*.json")}
    report("single split: the test side (today's 95.2 run)", counts(split))
