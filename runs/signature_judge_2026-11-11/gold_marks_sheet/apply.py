"""Write Andrew's verdicts on a judge + Jev sheet (copied from bulk_sheet/apply.py for the gold additions, 2026-11-11;
edit accordingly"). Per card, only when the field is still as it was when the edit was proposed (his own fixes on
the review page win):

    mark as signature + yes        -> marked hand-written (source signature_judge, checked)
    unmark + no / adjacent         -> mark removed
    unmark + yes (incl. initials)  -> mark kept, tagged checked
    unsure / blank                 -> nothing

The blueprints (and open working copies) are copied to before/ first.
"""
import json, shutil, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from petey_dataset.blueprints import blueprint_paths, working_path
from petey.validate import printed_fields as pf

HERE = Path(__file__).parent
P = blueprint_paths()
NOW = time.strftime("%Y-%m-%d %H:%M:%S")
CHECK = f"{HERE.name} {NOW[:10]}"
cards = {c["code"]: c for c in json.load(open(HERE / "cards.json"))}
todo = defaultdict(list)
for v in json.load(open(HERE / "verdicts.json")):
    c = cards[v["code"]]
    if v["verdict"] in ("yes", "no", "adj") and not v.get("invalid"):
        todo[c["bid"]].append((c["id"], c["kind"], v["verdict"]))


def one(item):
    bid, items = item
    skipped = []
    def edit(bp):
        out = []
        by_id = {s.get("x_petey_id"): (n, s) for n, s in (bp.get("fields") or {}).items() if isinstance(s, dict)}
        for fid, kind, verdict in items:
            if fid not in by_id:
                skipped.append(f"{fid}: gone"); continue
            n, s = by_id[fid]; t = s.get(pf.TAG)
            if kind == "mark as signature":
                if verdict != "yes":
                    continue
                if t or not pf.is_text(s):
                    skipped.append(f"{n}: already marked or not a text field"); continue
                s[pf.TAG] = {"source": "signature_judge", "when": NOW, "checked": CHECK}
                out.append(f"{n}: printed (hand-written), signature judge + Jev, checked on the {HERE.name}")
            else:
                if not t:
                    skipped.append(f"{n}: no longer marked"); continue
                if verdict == "yes":
                    if isinstance(t, dict) and not t.get("checked"):
                        t["checked"] = CHECK; out.append(f"{n}: printed kept (checked on the {HERE.name})")
                else:
                    s.pop(pf.TAG)
                    out.append(f"{n}: not printed (judged {'adjacent' if verdict == 'adj' else 'not a signature'} on the {HERE.name})")
        return out
    try:
        lines = pf.write(bid, edit, "sweep", P[bid])
        return bid, lines, sorted(set(skipped))
    except Exception as e:
        return bid, f"ERROR {e!r}", []


if __name__ == "__main__":
    B = HERE / "before"; B.mkdir(exist_ok=True)
    for b in todo:
        shutil.copy2(P[b], B / f"{b}.bpt")
        wp = working_path(b, P)
        if str(wp) != str(P[b]): shutil.copy2(wp, B / f"{b}__draft.bpt")
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, todo.items()))
    json.dump({b: {"changes": c, "skipped": s} for b, c, s in res}, open(HERE / "applied.json", "w"), indent=1)
    lines = [ln for _, c, _ in res if not isinstance(c, str) for ln in c]
    skips = [x for _, _, s in res for x in s]
    errs = [r for r in res if isinstance(r[1], str)]
    print(f"marked {sum('judge + Jev' in ln for ln in lines)}, unmarked {sum('not printed' in ln for ln in lines)}, "
          f"checked {sum('kept' in ln for ln in lines)}, skipped {len(skips)} (already changed), errors {len(errs)}")
    for s in skips: print("  skip", s)
    for e in errs: print("  ", e[0], e[1][:200])
