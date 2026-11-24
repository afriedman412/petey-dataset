"""Position test, scoring (2026-11-23): each detector's boxes on the swapped pages (swap_pages.py + ablate_predict.py)
moved back to where that part sits on the real page (a box goes with the part its centre is in), then scored against
the untouched key with the benchmark scorer; each version compared with the untouched page (orig) and the control
(same: saved again, nothing moved) on the same pages. Cuts as in ablate_score.py. Writes swap_report.md and
swap_results.json in --preds.

    PETEY_DATASET=<repo> python swap_score.py --key key/test --swap swap --preds preds
"""
import argparse, collections, json
from pathlib import Path

from petey_dataset.benchmark.score import score_page

CUT = {"ours_s1": 0.50, "ffdetr": 0.40, "ffdnet": 0.30, "both_s1": 0.50}
ORDER = ["ours_s1", "both_s1", "ffdetr", "ffdnet", "3c"]
TYPED = {"3c"}
TKEYS = ("found_hit", "found_found", "found_key", "kind_right") + tuple(
    f"type_{t}_{x}" for t in ("text", "choice", "printed") for x in ("key", "found", "hit"))


def back(rect, m, version):
    """A box in swapped-page points -> real-page points."""
    if version == "same":
        return rect
    axis = 1 if version == "tb" else 0               # rect index offset: y for tb, x for lr
    s = m["scale"]
    o = m["origin"][axis]
    size = m["px"][axis] / s                          # page extent along the swap, in points
    cut = m["cut_px"] / s
    lo, hi = rect[axis] - o, rect[axis + 2] - o
    centre = (lo + hi) / 2
    shift = cut if centre < size - cut else cut - size  # top part of the swapped page came from below the seam
    r = list(rect)
    r[axis], r[axis + 2] = lo + shift + o, hi + shift + o
    return r


def f1(c):
    p = c["found_hit"] / c["found_found"] if c["found_found"] else 0.0
    r = c["found_hit"] / c["found_key"] if c["found_key"] else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def score(m_, version, pids, keys, man, P):
    t = collections.Counter()
    for pid in pids:
        f = P / m_ / version / f"{pid}.json"
        fields = [x for x in json.load(f.open())["fields"] if x["score"] >= CUT[m_]] if f.exists() else []
        if version in ("tb", "lr", "same"):
            fields = [{**x, "rect": back(x["rect"], man[version][pid], version)} for x in fields]
        s = score_page(keys[pid], {"fields": fields, "groups": []})
        t += collections.Counter({k: s[k] for k in TKEYS})
    return t


def typed(c):
    return {"right": c["kind_right"] / max(c["found_hit"], 1),
            **{t: 2 * c[f"type_{t}_hit"] / max(c[f"type_{t}_found"] + c[f"type_{t}_key"], 1) for t in ("text", "choice", "printed")}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--swap", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--pages", help="a JSON list of page ids: score these only")
    ap.add_argument("--tag", default="", help="suffix for the report files")
    ap.add_argument("--cut", nargs="*", default=[], help="model=cut pairs (e.g. 3c=0.45: the text ablation's pick)")
    a = ap.parse_args()
    for mc in a.cut:
        k, v = mc.split("="); CUT[k] = float(v)
    P = Path(a.preds)
    keys = {p.stem: json.load(p.open()) for p in Path(a.key).glob("*.json") if p.stem != "index"}
    if a.pages:
        want = set(json.load(open(a.pages)))
        keys = {k: v for k, v in keys.items() if k in want}
    man = {v: {m["pid"]: m for m in json.load((Path(a.swap) / v / "manifest.json").open())} for v in ("tb", "lr", "same")}
    models = [m for m in ORDER if (P / m / "tb").exists()]
    res = {}
    L = ["# Position test report", "", "F1 on the test pages: halves swapped (tb: top/bottom, lr: left/right) vs the untouched page"
         " and the control (saved again, nothing moved), on the same pages each time.", "",
         "| detector | swap | pages | untouched | control | swapped | P untouched | P swapped | R untouched | R swapped |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m_ in models:
        res[m_] = {}
        for v in ("tb", "lr"):
            pids = sorted(set(man[v]) & set(man["same"]) & set(keys))
            raw = {x: score(m_, x, pids, keys, man, P) for x in ("orig", "same", v)}
            o, c, s = (f1(raw[x]) for x in ("orig", "same", v))
            res[m_][v] = {"pages": len(pids), "orig": o, "same": c, "swapped": s,
                          "typed": {x: typed(raw[x]) for x in raw} if m_ in TYPED else None}
            L.append(f"| {m_} | {v} | {len(pids)} | {o[0]:.1%} | {c[0]:.1%} | {s[0]:.1%} | {o[1]:.1%} | {s[1]:.1%} | {o[2]:.1%} | {s[2]:.1%} |")
    tm = [m for m in models if m in TYPED]
    if tm:
        L += ["", "Typing (typed right = share of found values given the key's type; per type F1 of found AND typed that type):", "",
              "| detector | swap | measure | untouched | control | swapped |", "|---|---|---|---|---|---|"]
        for m_ in tm:
            for v in ("tb", "lr"):
                ty = res[m_][v]["typed"]
                for meas in ("right", "text", "choice", "printed"):
                    L.append(f"| {m_} | {v} | {'typed right' if meas == 'right' else meas + ' F1'} | {ty['orig'][meas]:.1%} | "
                             f"{ty['same'][meas]:.1%} | {ty[v][meas]:.1%} |")
    n_all = len(keys)
    L += ["", f"Pages with a clean seam: tb {len(man['tb'])}, lr {len(man['lr'])}; pages scored {n_all}"
          + (f" (only {a.pages})" if a.pages else "") + ". Cuts: " + ", ".join(f"{m} {CUT.get(m)}" for m in models)]
    json.dump(res, (P / f"swap_results{a.tag}.json").open("w"), indent=1)
    (P / f"swap_report{a.tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
