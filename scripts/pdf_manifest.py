"""Write the checksum lists of the PDFs a dataset build reads (petey_dataset.pdfs; petey/docs/PLAN_DATASET_BUILD_2026-11-22.md,
step 1): registry/pdfs/<area>.json from the local files and the bucket's listing. Run after an upload
(scripts/push_blanks.sh for the blanks); a file whose bucket copy is missing or differs stays out of the list and is
named, and the command exits 1.

    PYTHONPATH=. venv/bin/python scripts/pdf_manifest.py [source_pdfs] [wild_gov] [wild_private]   (default: all)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petey_dataset import pdfs as P  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("areas", nargs="*", default=list(P.AREAS), choices=list(P.AREAS))
    a = ap.parse_args()
    bad = 0
    for area in a.areas:
        root, prefix = P.AREAS[area]
        objects = P.listing(prefix)
        forms = None
        if area != "source_pdfs":
            with (P.ACQ / area / "fetched.jsonl").open() as f:
                forms = P.bulk_forms(f)
        man, problems = P.make(area, root, prefix, objects, forms,
                               progress=lambda n: print(f"  {area}: {n} files", flush=True))
        out = P.write(area, man)
        line = f"{area}: {len(man['files'])} files"
        if forms is not None:
            line += f", {len(man['forms'])} of {len(forms)} kept forms"
        print(line + f", {man['only in the bucket']} only in the bucket -> {out.relative_to(P.D.ROOT)}")
        for why, rels in problems.items():
            if rels:
                bad += len(rels)
                print(f"  {why}: {len(rels)}  " + ", ".join(rels[:10]) + (" ..." if len(rels) > 10 else ""))
    sys.exit(1 if bad else 0)
