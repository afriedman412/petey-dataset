"""How the corrections in per_form.csv are spread (Andrew, 2026-11-23: "what is the distribution of these errors?"):
over forms (rate bands, concentration), by section and by domain (runs/benchmark/domains.json). A correction is a
saved field that was moved, reshaped or added; deleted publisher boxes are counted apart, against publisher boxes.

    venv/bin/python runs/training/label_quality_2026-11-23/distribution.py   -> distribution.txt
"""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
DOMAINS = HERE.parents[1] / "benchmark" / "domains.json"
BANDS = [(0.0, 0.01), (0.01, 0.05), (0.05, 0.10), (0.10, 0.25), (0.25, 0.50), (0.50, 1.01)]


def bands(rows, key, out):
    n = len(rows)
    zero = [r for r in rows if r[key] == 0]
    out.append(f"  none        {len(zero):>5} forms {len(zero) / n:>4.0%}")
    for lo, hi in BANDS:
        c = [r for r in rows if lo < r[key] <= hi]
        out.append(f"  {lo:>4.0%}-{min(hi, 1):<4.0%}  {len(c):>5} forms {len(c) / n:>4.0%}   corrections "
                   f"{sum(r['fix'] for r in c):>6,}")


if __name__ == "__main__":
    rows = list(csv.DictReader(open(HERE / "per_form.csv")))
    for r in rows:
        for k in r:
            if k != "form":
                r[k] = int(r[k])
        r["geom"] = r["moved"] + r["reshaped"]
        r["fix"] = r["geom"] + r["added"]
        r["rate"] = r["fix"] / max(r["fields"], 1)
        r["add_rate"] = r["added"] / max(r["fields"], 1)
    n, tot = len(rows), sum(r["fix"] for r in rows)
    out = [f"{n} forms with publisher widgets, {sum(r['fields'] for r in rows):,} saved fields, {tot:,} corrections",
           "", "share of a form's fields corrected (moved, reshaped or added):"]
    bands(rows, "rate", out)
    out += ["share of a form's fields added (no publisher box):"]
    bands(rows, "add_rate", out)
    rates = sorted(r["rate"] for r in rows)
    out += ["", f"per-form rate: median {statistics.median(rates):.1%}, 75th {rates[int(0.75 * n)]:.1%}, "
                f"90th {rates[int(0.9 * n)]:.1%}", "concentration (forms ranked by corrections):"]
    acc, ranked = 0, sorted(rows, key=lambda r: -r["fix"])
    cuts = {1, 10, round(0.01 * n), round(0.05 * n), round(0.10 * n), round(0.20 * n)}
    for i, r in enumerate(ranked, 1):
        acc += r["fix"]
        if i in cuts:
            out.append(f"  top {i:>4} forms ({i / n:>4.0%}) carry {acc / tot:>4.0%} of corrections")
    out.append(f"  worst form: {ranked[0]['form']} {ranked[0]['fix']} corrections")

    def table(title, key_of):
        g = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
        for r in rows:
            v = g[key_of(r)]
            v[0] += 1; v[1] += r["fields"]; v[2] += r["geom"]; v[3] += r["added"]; v[4] += r["removed"]; v[5] += r["pub"]
        res = ["", f"{title:<30} forms   fields  moved/reshaped  added  deleted (of publisher boxes)"]
        for k, v in sorted(g.items(), key=lambda t: -t[1][1]):
            res.append(f"{k:<30} {v[0]:>5} {v[1]:>8,}  {v[2] / v[1]:>13.1%} {v[3] / v[1]:>6.1%} {v[4] / max(v[5], 1):>7.1%}")
        return res

    dom = json.loads(DOMAINS.read_text())
    out += table("section", lambda r: r["form"].split("__")[0])
    out += table("domain", lambda r: (dom.get(r["form"]) or {}).get("domain") or "(no domain tag)")
    (HERE / "distribution.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
