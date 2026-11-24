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


def test_a_box_listed_under_two_types_keeps_the_higher():
    # Andrew, 2026-11-14: one field, the higher type, every type's score kept
    import cut_and_score
    got = cut_and_score.merge_types([
        {"id": "w0", "kind": "text", "score": 0.2, "rect": [1, 2, 3, 4]},
        {"id": "w1", "kind": "choice", "score": 0.7, "rect": [1, 2, 3, 4]},
        {"id": "w2", "kind": "text", "score": 0.9, "rect": [5, 6, 7, 8]}])
    assert len(got) == 2
    a = next(f for f in got if f["rect"] == [1, 2, 3, 4])
    assert a["kind"] == "choice" and a["score"] == 0.7 and a["id"] == "w1" and a["types"] == {"text": 0.2, "choice": 0.7}
    b = next(f for f in got if f["rect"] == [5, 6, 7, 8])
    assert b["kind"] == "text" and b["types"] == {"text": 0.9}


def test_hybrid_output_carries_the_scores():
    # test output only, matched to the detector's boxes by rect; blueprints carry no scores (Andrew, 2026-11-14)
    import hybrid
    det = [{"id": "w0", "rect": [10.0, 20.0, 30.0, 40.0], "score": 0.9, "types": {"text": 0.9}},
           {"id": "w1", "rect": [50.004, 60.0, 70.0, 80.0], "score": 0.6, "types": {"choice": 0.6, "text": 0.3}}]
    pred = {"fields": [{"id": "p1_f1", "rect": [10.0, 20.0, 30.0, 40.0]}, {"id": "p1_o1.opt1", "rect": [50.0, 60.0, 70.0, 80.0]},
                       {"id": "p1_f2", "rect": [1.0, 2.0, 3.0, 4.0]}], "groups": []}
    out = {f["id"]: f for f in hybrid.with_scores(pred, det)["fields"]}
    assert out["p1_f1"]["score"] == 0.9 and out["p1_f1"]["types"] == {"text": 0.9}
    assert out["p1_o1.opt1"]["score"] == 0.6 and out["p1_o1.opt1"]["types"] == {"choice": 0.6, "text": 0.3}
    assert "score" not in out["p1_f2"]                 # no detector box there: nothing added


def test_train_aug_settings_never_flip():
    # Andrew, 2026-11-21: no mirroring; small tilts, speckle and noise picked on val by pilot runs
    import importlib.util
    spec = importlib.util.spec_from_file_location("train", ROOT / "runs" / "training" / "remote" / "train.py")
    train = importlib.util.module_from_spec(spec); spec.loader.exec_module(train)
    assert train.AUG["default"] is None and train.AUG["none"] == {}
    for name in ("light", "medium"):
        cfg = train.AUG[name]
        assert "HorizontalFlip" not in cfg and "VerticalFlip" not in cfg
        assert cfg["Rotate"]["limit"] <= 1.0                       # small tilts only: big ones fatten long boxes
    assert train.AUG["light"]["Rotate"]["limit"] < train.AUG["medium"]["Rotate"]["limit"]


def test_the_next_train_damage_is_speckle_and_noise_without_tilt():
    # Andrew, 2026-11-23: the pilots' pick for the next full train: medium's noise and speckle, no tilt, no flip
    import importlib.util
    spec = importlib.util.spec_from_file_location("train", ROOT / "runs" / "training" / "remote" / "train.py")
    train = importlib.util.module_from_spec(spec); spec.loader.exec_module(train)
    cfg = train.AUG["speckle_noise"]
    assert set(cfg) == {"GaussNoise", "SaltAndPepper"}
    assert cfg["GaussNoise"] == train.AUG["medium"]["GaussNoise"] and cfg["SaltAndPepper"] == train.AUG["medium"]["SaltAndPepper"]


def test_ignored_forms_stay_out_of_training():
    # Andrew, 2026-11-21: "ignored is ignored, stays out of everything"; a scraped form ignored under one section prefix
    # drops its rows under another
    import coco
    rows = [{"form": "bm__sd_1"}, {"form": "wild__wg_2"}, {"form": "bm__pb_3"}]
    assert coco.drop_ignored(rows, {"bm__sd_1": {}, "bulk__wg_2": {}}) == [{"form": "bm__pb_3"}]
