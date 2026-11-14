"""The detector's training scripts (runs/training): the two label rules Andrew set on 2026-11-09."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runs" / "training"))


def test_thin_box_rule_keeps_small_checkboxes():
    import export
    assert export.sliver([0, 0, 2, 20])            # the junk review's two-point slivers go
    assert not export.sliver([0, 0, 3.8, 6.7])     # a small checkbox stays (Andrew: "lots of small checkboxes")
    assert not export.sliver([0, 0, 2, 5])         # under 3x as long: not a sliver
    assert export.sliver([0, 0, 30, 3])            # a thin horizontal rule goes too


def test_near_empty_is_judged_against_the_page_boxes():
    import decide
    page = {"n_cand_empty": 20, "n_cov_empty": 2, "n_pub": 5}
    assert decide.near_empty(page)
    busy = {"n_cand_empty": 13, "n_cov_empty": 3, "n_pub": 190}     # a 190-box page is not near-empty for 10 open lines
    assert not decide.near_empty(busy)
    few = {"n_cand_empty": 6, "n_cov_empty": 0, "n_pub": 0}         # under CAND_MIN uncovered places: no call
    assert not decide.near_empty(few)


def test_train_takes_resume():
    import subprocess
    out = subprocess.run([sys.executable, str(ROOT / "runs" / "training" / "remote" / "train.py"), "--help"],
                         capture_output=True, text=True, check=True).stdout
    assert "--resume" in out                       # a finished run carries on to more epochs (Andrew 2026-11-10)
