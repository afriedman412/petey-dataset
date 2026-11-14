"""Plan C1 (petey docs/PLAN_LOCAL_STAGES_2026-11-13.md): detectors on the CommonForms test pages (runs/benchmark/cf_key,
1,000 English pages), each at the cut picked on OUR val side (cut_and_score.py's rule), FFDNet-L as published.
Reported on all 1,000 and on the pages whose PDF is not in training set v2: 203 CommonForms test files are among v2's
scraped training forms (both come from the SafeDocs crawl; wild__wp_ / safe__wp_ / bulk__wp_ ids are its url ids,
CommonForms page names its file numbers, mapped through runs/acquisition/safedocs/candidates.jsonl). 2026-11-14.

    venv/bin/python runs/training/cf_score.py rfdetr_v2_both rfdetr_3c_both_e30 ... [--fixed ffdnet_l]
        <name>: key-page predictions predictions/<name>_all (for the val cut) and predictions/<name>_cf_all;
        <name>=<cf name> when the two differ (rfdetr_coco_1120_v2pages=rfdetr_coco_1120)
        --fixed: cf_predictions/<name>, already cut
"""
import argparse, collections, json, re
from pathlib import Path

import petey_dataset as D
from petey_dataset.benchmark.score import score_page

import cut_and_score as C

CF = D.BENCHMARK / "cf_key"
CUTS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7]


def seen_files() -> set:
    """CommonForms file numbers whose PDF is a v2 training (or val) form."""
    u2f = {}
    for fn in ("candidates.jsonl", "fetched.jsonl", "fetched_gov.jsonl"):
        for line in (D.RUNS / "acquisition/safedocs" / fn).open():
            d = json.loads(line)
            u2f.setdefault(d["url_id"], d["file_name"].split(".")[0])
    out = set()
    for f in ("ours", "wild"):
        for line in (Path(__file__).parent / "v2_3c/labels" / f"{f}.jsonl").open():
            m = re.match(r"\w+?__(wp|sd)_(\d+)$", json.loads(line)["form"])
            if m and m.group(2) in u2f:
                out.add(u2f[m.group(2)])
    return out


def cf_score(folder: Path, cut: float, pages: list) -> collections.Counter:
    tot = collections.Counter()
    for pid in pages:
        key = json.load((CF / f"{pid}.json").open())
        d = json.load((folder / f"{pid}.json").open())
        tot += score_page(key, {"fields": [x for x in C.merge_types(d["fields"]) if x.get("score", 1) >= cut],
                                "groups": []})
    return tot


def line(lab: str, c: collections.Counter) -> str:
    F, P, R = C.f1(c)
    s = C.f1({"found_hit": c["type_printed_hit"], "found_found": c["type_printed_found"],
              "found_key": c["type_printed_key"]})[0]
    return f"  {lab:12s} fields found F1 {F:6.1%}  P {P:6.1%}  R {R:6.1%}   signatures F1 {s:6.1%}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--fixed", nargs="*", default=[])
    a = ap.parse_args()
    seen = seen_files()
    allp = [e["page_id"] for e in json.load((CF / "index.json").open())]
    unseen = [p for p in allp if p.split("__")[1] not in seen]
    print(f"{len(allp)} CommonForms pages, {len(allp) - len(unseen)} of them from a v2 training form")
    runs = [(n, D.BENCHMARK / "predictions" / f"{n.split('=')[-1]}_cf_all",
             max(CUTS, key=lambda k: C.f1(C.score(n.split("=")[0], "val", k)[0])[0])) for n in a.names]
    runs += [(n, D.BENCHMARK / "cf_predictions" / n, 0) for n in a.fixed]
    for n, folder, cut in runs:
        print(f"{n} (cut {cut}{', as published' if cut == 0 else ', picked on our val'})")
        print(line(f"{len(unseen)} unseen", cf_score(folder, cut, unseen)))
        print(line(f"all {len(allp)}", cf_score(folder, cut, allp)))
