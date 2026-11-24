"""Text ablation, scoring (2026-11-23): every detector x version (ablate_predict.py output) scored against the key's
test pages with the benchmark scorer (fields found, P / R / F1), each detector at one fixed cut for every version:
ours_s1 0.50 (its val cut), ffdnet 0.30 (the benchmark's), ffdetr and both_s1 at their best cut on the untouched
pages (marked; no val predictions here). Also: the same on the test pages CommonForms trained on (FFDNet / FFDetr saw
them; runs/benchmark/commonforms_seen.json) vs the rest, and which key values found on the untouched page are lost in
each version, by kind and open line vs drawn. Writes ablate_report.md and ablate_results.json in --preds.

    PETEY_DATASET=<repo> python ablate_score.py --key <build>/key/test --preds preds --seen commonforms_seen.json
"""
import argparse, collections, json
from pathlib import Path

from petey_dataset.benchmark.score import score_page
from probe_regions import key_units, matched

CUT = {"ours_s1": 0.50, "ffdnet": 0.30}
CUTS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
VERSIONS = ["orig", "helv", "cour", "scramble", "blank"]
ORDER = ["ours_s1", "both_s1", "ffdetr", "ffdnet", "3c"]
TYPED = {"3c"}                                       # detectors that give each box a type (text / choice / printed)
TKEYS = ("found_hit", "found_found", "found_key", "kind_right") + tuple(
    f"type_{t}_{x}" for t in ("text", "choice", "printed") for x in ("key", "found", "hit"))


def f1(c):
    p = c["found_hit"] / c["found_found"] if c["found_found"] else 0.0
    r = c["found_hit"] / c["found_key"] if c["found_key"] else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def cut_pred(f, cut):
    return {"fields": [x for x in json.load(f.open())["fields"] if x["score"] >= cut], "groups": []} if f.exists() else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--seen", required=True)
    ap.add_argument("--pages", help="a JSON list of page ids: score these only")
    ap.add_argument("--tag", default="", help="suffix for the report files")
    a = ap.parse_args()
    keys = {p.stem: json.load(p.open()) for p in sorted(Path(a.key).glob("*.json")) if p.stem != "index"}
    keys = {k: v for k, v in keys.items() if v.get("fields") is not None}
    if a.pages:
        want = set(json.load(open(a.pages)))
        keys = {k: v for k, v in keys.items() if k in want}
    seen = set(json.load(open(a.seen))["pages"])
    P = Path(a.preds)
    models = [m for m in ORDER if (P / m / "orig").exists()]
    res, L = {}, []
    for m in models:
        cut, picked = CUT.get(m), False
        if cut is None:                                  # best cut on the untouched pages
            def tot(c):
                t = collections.Counter()
                for pid, k in keys.items():
                    s = score_page(k, cut_pred(P / m / "orig" / f"{pid}.json", c))
                    t += collections.Counter({x: s[x] for x in TKEYS})
                return t
            cut, picked = max(CUTS, key=lambda c: f1(tot(c))[0]), True
        res[m] = {"cut": cut, "cut_picked_on_orig": picked, "versions": {}}
        found_orig = {}
        for v in VERSIONS:
            if not (P / m / v).exists():
                continue
            groups = {"all": collections.Counter(), "seen": collections.Counter(), "unseen": collections.Counter()}
            lost = collections.Counter()
            for pid, k in keys.items():
                pred = cut_pred(P / m / v / f"{pid}.json", cut)
                s = score_page(k, pred)
                c = collections.Counter({x: s[x] for x in TKEYS})
                groups["all"] += c
                groups["seen" if pid in seen else "unseen"] += c
                # key values found on the untouched page and lost here
                got = matched(k, pred or {"fields": [], "groups": []})
                if v == "orig":
                    found_orig[pid] = got
                else:
                    units, ukind, k_unit, _ = key_units(k)
                    open_ids = {f["id"] for f in k["fields"] if f.get("open")}
                    open_units = {k_unit[f] for f in open_ids if f in k_unit}
                    for u in found_orig.get(pid, set()) - got:
                        lost[(ukind[u], "open" if u in open_units else "drawn")] += 1
            res[m]["versions"][v] = {g: dict(zip(("f1", "p", "r"), f1(c))) | {"key": c["found_key"]} for g, c in groups.items()}
            ca = groups["all"]
            res[m]["versions"][v]["typed"] = {"right": ca["kind_right"] / max(ca["found_hit"], 1),
                                              **{t: 2 * ca[f"type_{t}_hit"] / max(ca[f"type_{t}_found"] + ca[f"type_{t}_key"], 1)
                                                 for t in ("text", "choice", "printed")}}
            res[m]["versions"][v]["lost"] = {f"{a_}/{b_}": n for (a_, b_), n in sorted(lost.items())}
    json.dump(res, (P / f"ablate_results{a.tag}.json").open("w"), indent=1)
    L += ["# Text ablation report", "", "F1 on the test pages (fields found); each detector at one cut for every version.", "",
          "| detector | cut | " + " | ".join(VERSIONS) + " |", "|---|---|" + "---|" * len(VERSIONS)]
    for m in models:
        r = res[m]
        L.append(f"| {m} | {r['cut']:.2f}{' *' if r['cut_picked_on_orig'] else ''} | " +
                 " | ".join(f"{r['versions'][v]['all']['f1']:.1%}" if v in r["versions"] else "-" for v in VERSIONS) + " |")
    L += ["", "\\* cut picked on the untouched test pages (no val predictions here).", "",
          "Recall (share of key values found):", "", "| detector | " + " | ".join(VERSIONS) + " |", "|---|" + "---|" * len(VERSIONS)]
    for m in models:
        L.append(f"| {m} | " + " | ".join(f"{res[m]['versions'][v]['all']['r']:.1%}" if v in res[m]["versions"] else "-"
                                          for v in VERSIONS) + " |")
    n_seen = sum(p in seen for p in keys)
    L += ["", f"F1 on the {n_seen} test pages CommonForms trained on (seen) vs the other {len(keys) - n_seen} (unseen):", "",
          "| detector | pages | " + " | ".join(VERSIONS) + " |", "|---|---|" + "---|" * len(VERSIONS)]
    for m in models:
        for g in ("seen", "unseen"):
            L.append(f"| {m} | {g} | " + " | ".join(f"{res[m]['versions'][v][g]['f1']:.1%}" if v in res[m]["versions"] else "-"
                                                     for v in VERSIONS) + " |")
    typed = [m for m in models if m in TYPED]
    if typed:
        L += ["", "Typing (detectors that give a type): typed right = share of found values given the key's type; per type, F1 of"
              " found AND typed that type (printed = signatures and initials):", "",
              "| detector | measure | " + " | ".join(VERSIONS) + " |", "|---|---|" + "---|" * len(VERSIONS)]
        for m in typed:
            for meas in ("right", "text", "choice", "printed"):
                L.append(f"| {m} | {'typed right' if meas == 'right' else meas + ' F1'} | " +
                         " | ".join(f"{res[m]['versions'][v]['typed'][meas]:.1%}" if v in res[m]["versions"] else "-"
                                    for v in VERSIONS) + " |")
    L += ["", f"Pages scored: {len(keys)}" + (f" (only {a.pages})" if a.pages else ""),
          "", "Key values found on the untouched page and lost in each version (kind / open line or drawn):", ""]
    for m in models:
        for v in VERSIONS[1:]:
            if v in res[m]["versions"]:
                L.append(f"- {m} {v}: " + ", ".join(f"{k} {n}" for k, n in res[m]["versions"][v]["lost"].items()))
    (P / f"ablate_report{a.tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
