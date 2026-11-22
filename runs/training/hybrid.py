"""The hybrid (step 1 of docs/PLAN_DETECTOR_TRAINING_2026-11-08.md, step 6 of the 2026-11-09 plan): a detector's boxes
through the light path's later stages in place of our finder, for the full structure score. For each test-side key
page with a prediction in runs/benchmark/predictions/<name>: the boxes typed first by the type model
(eval/benchmark_light.retype: a one-class detector gives no kinds, and build() keeps given kinds as a publisher's; a choice box goes in as "checkbox", what the stub calls a mark),
then into eval/flat_light.build(boxes=...), which skips the finder, the screen and the line splits and does
printed-by-caption, split values and option groups (code rules + Jev's joins: an API call per
page with two or more marks), then eval/benchmark_light.to_prediction into predictions/<name>_hybrid/<page id>.json.
Pages already there are skipped. Run from the petey repo:

    PYTHONPATH=.:eval venv/bin/python <petey-dataset>/runs/training/hybrid.py rfdetr_ours [--limit N] [--side test] [--no-jev]
--no-jev: Jev's joins off, option groups from the layout rules alone (predictions/<name>_hybrid_nojev): the fully
local pipeline. --models DIR --pids FILE --suffix S: a fold's constants for the type / printed / split models
(runs/training/kfold_models/fold<k>), its held-out pages, its own output folder (the k-fold, 2026-11-10).
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, "eval")
import petey_dataset as D

PRED = D.BENCHMARK / "predictions"
split = json.load((D.RUNS / "inventory/formats/v2/split.json").open())["split"]


def pages(side):
    return [e["page_id"] for e in json.load((D.KEY / "index.json").open()) if split.get(e["page_id"].rsplit("__p", 1)[0]) == side]


def with_scores(pred, det):
    """The detector's score and per-type scores on each output field, matched to the detector's boxes by rect (the
    build moves no given box: line splits are off for given boxes). Test output only: blueprints carry no scores
    (2026-11-14, Andrew: "I don't think blueprints should include the scores")."""
    by = {tuple(round(float(c), 2) for c in f["rect"]): f for f in det}
    for f in pred["fields"]:
        d = by.get(tuple(f["rect"]))
        if d and d.get("score") is not None:
            f["score"] = d["score"]
        if d and d.get("types"):
            f["types"] = d["types"]
    return pred


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("--limit", type=int); ap.add_argument("--side", default="test")
    ap.add_argument("--no-jev", action="store_true", help="option groups from the layout rules only: fully local (Andrew, 2026-11-10)")
    ap.add_argument("--models", help="a folder with {type,printed,split}_model.json: those constants in place of the modules' (a fold's)")
    ap.add_argument("--pids", help="a JSON list of page ids: only these")
    ap.add_argument("--suffix", help="output folder suffix (default _hybrid / _hybrid_nojev)")
    a = ap.parse_args()
    import flat_light as FL
    import benchmark_light as BL
    if a.no_jev:
        FL._ask_all = lambda jobs, workers: ({}, 0)
    if a.models:
        from petey.validate import printed_model, split_model, type_model
        for mod, name in ((type_model, "type"), (printed_model, "printed"), (split_model, "split")):
            c = json.loads((Path(a.models) / f"{name}_model.json").read_text())
            mod.VOCAB, mod.MEAN, mod.STD, mod.WEIGHTS, mod.CUT = tuple(c["VOCAB"]), c["MEAN"], c["STD"], c["WEIGHTS"], c["CUT"]
    suffix = a.suffix or ("_hybrid_nojev" if a.no_jev else "_hybrid")
    out = PRED / f"{a.name}{suffix}"; out.mkdir(exist_ok=True)
    log = (PRED / f"{a.name}{suffix}_log.jsonl").open("a")
    want = set(json.load(open(a.pids))) if a.pids else None
    todo = [p for p in (sorted(want) if want else pages(a.side)) if (PRED / a.name / f"{p}.json").exists() and not (out / f"{p}.json").exists()]
    todo = todo[:a.limit] if a.limit else todo
    print(len(todo), "pages", flush=True)
    t0 = time.time(); tok = 0
    for i, pid in enumerate(todo):
        pdf = D.KEY / "pages" / f"{pid}.pdf"
        pred = json.loads((PRED / a.name / f"{pid}.json").read_text())
        BL.retype(pred, pdf)
        boxes = [{"id": str(j + 1), "page": 1, "rect": f["rect"], "kind": "checkbox" if f.get("kind") == "choice" else "text",
                  "conf": f.get("score", 1.0)} for j, f in enumerate(pred.get("fields") or [])]
        try:
            bp, info = FL.build(pdf, f"{a.name}:{pid}", workers=4, boxes=boxes)
            bp["source_pdf"] = str(pdf.resolve())
            (out / f"{pid}.json").write_text(json.dumps(with_scores(BL.to_prediction(bp), pred["fields"])))
            tok += info.get("tokens", 0) or 0
            log.write(json.dumps({"page_id": pid, "tokens": info.get("tokens"), "kept": info.get("kept"), "splits": info.get("split_values")}) + "\n"); log.flush()
        except Exception as e:  # noqa
            log.write(json.dumps({"page_id": pid, "error": f"{type(e).__name__}: {e}"}) + "\n"); log.flush()
            print("error", pid, type(e).__name__, str(e)[:100], flush=True)
        if (i + 1) % 20 == 0 or i + 1 == len(todo):
            el = time.time() - t0
            print(f"{i + 1} pages, {el:.0f}s, {tok} tokens, {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left", flush=True)
