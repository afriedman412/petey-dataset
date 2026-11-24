"""The training scripts write the set named by TRAINING_SET (2026-11-12: v2, the bulk forms + the cleaned labels); v1
stays the default so the runs already made on it reproduce."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "runs" / "training"


def _out(script, env):
    code = f"import sys; sys.path.insert(0, {str(T)!r}); import {script} as m; print(m.OUT)"
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          env={**os.environ, **env}).stdout.strip()


def test_set_defaults_to_v1_and_follows_the_variable():
    assert _out("coco", {}).endswith("/v1")
    assert _out("coco", {"TRAINING_SET": "v2"}).endswith("/v2")
    # test_pages.py renders on import (no main guard): read its source instead of running it
    assert 'os.environ.get("TRAINING_SET", "v1") / "key_pages"' in (T / "test_pages.py").read_text()


def test_validated_bulk_forms_train():
    src = (T / "export.py").read_text()
    assert '("wild__", "safe__", "bulk__")' in src      # validated scraped forms outside the split go to train


def test_three_classes_in_coco():
    # CLASSES=3 (2026-11-13): a category a kind; checkbox / radio count as choice, signature as printed
    code = (f"import sys; sys.path.insert(0, {str(T)!r}); import coco as c; "
            "print(c.CLASSES, [x['name'] for x in c.CATEGORIES], c.CATEGORY['radio'], c.CATEGORY['signature'])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "CLASSES": "3"}).stdout.strip()
    assert out == "3 ['text', 'choice', 'printed'] 2 3"


def test_predicted_class_numbers_start_at_zero():
    # rfdetr numbers classes from 0 (2026-11-14: mapping 1-3 mislabelled every three-class prediction)
    assert 'KIND = {0: "text", 1: "choice", 2: "printed", 3: "group"}' in (T / "remote" / "predict.py").read_text()


def test_merge_maps_kinds_to_three_classes():
    sys.path.insert(0, str(T / "three_class"))
    import merge_3c
    assert merge_3c.CLASS["checkbox"] == merge_3c.CLASS["radio"] == "choice"
    assert merge_3c.CLASS["signature"] == merge_3c.CLASS["printed"] == "printed"
