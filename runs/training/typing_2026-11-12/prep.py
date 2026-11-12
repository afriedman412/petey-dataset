"""Typing models before / after today's label work (Andrew, 2026-11-12, option 1): the train side of split v2's key
pages as two key folders the eval/*_train.py scripts read (symlinks + a filtered index.json, as key_fold<k>_train):

    key_old   the key as it stood before the 2026-11-12 rebuild (page JSONs copied to keys/old; PDFs linked to the
              current key's, the page images are the same)
    key_new   the rebuilt key

and the test pages both hybrids are scored on: test-side key pages in BOTH keys with a COCO-start detector prediction.
"""
import json, os, sys
from pathlib import Path
import petey_dataset as D

HERE = Path(__file__).parent
BEFORE = Path(sys.argv[1])                     # the scratchpad copy of runs/benchmark/key taken before the rebuild
split = json.load((D.RUNS / "inventory/formats/v2/split.json").open())["split"]
side = lambda pid: split.get(pid.rsplit("__p", 1)[0])   # noqa: E731


def make(name, src_dir, pdfs):
    d = HERE / name
    (d / "pages").mkdir(parents=True, exist_ok=True)
    ix = [e for e in json.loads((src_dir / "index.json").read_text())
          if side(e["page_id"]) == "train" and (pdfs / f"{e['page_id']}.pdf").exists()]   # pages dropped since have no PDF
    for e in ix:
        pid = e["page_id"]
        for p, s in ((d / f"{pid}.json", src_dir / f"{pid}.json"), (d / "pages" / f"{pid}.pdf", pdfs / f"{pid}.pdf")):
            if not p.exists() and s.exists():
                os.symlink(s.resolve(), p)
    (d / "index.json").write_text(json.dumps(ix))
    return len(ix)


if __name__ == "__main__":
    old_copy = HERE / "keys" / "old"
    old_copy.mkdir(parents=True, exist_ok=True)
    for f in BEFORE.glob("*.json"):
        (old_copy / f.name).write_bytes(f.read_bytes())
    n_old = make("key_old", old_copy, D.KEY / "pages")
    n_new = make("key_new", D.KEY, D.KEY / "pages")
    old_ids = {e["page_id"] for e in json.loads((old_copy / "index.json").read_text())}
    pred = D.BENCHMARK / "predictions" / "rfdetr_coco_1120"
    test = [e["page_id"] for e in json.loads((D.KEY / "index.json").read_text())
            if side(e["page_id"]) == "test" and e["page_id"] in old_ids and (pred / f"{e['page_id']}.json").exists()]
    (HERE / "test_pids.json").write_text(json.dumps(test))
    print(f"train-side key pages: old {n_old}, new {n_new}; test pages for both hybrids: {len(test)}")
