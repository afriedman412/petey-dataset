"""The CommonForms detectors' boxes into the key's shape (eval/benchmark_ffd.py, 2026-11-05). The models run in
their own venv; the conversion needs none of it."""
import benchmark_ffd as F


def test_fractions_to_page_points():
    f = F.to_fields([(0, 0.91234, 0.1, 0.2, 0.5, 0.25), (1, 0.4, 0, 0, 1, 1), (2, 0.06, 0.5, 0.5, 0.6, 0.55)],
                    (612.0, 792.0))
    assert f[0] == {"id": "w0", "kind": "text", "score": 0.9123, "rect": [61.2, 158.4, 306.0, 198.0]}
    assert [x["kind"] for x in f] == ["text", "choice", "printed"] and f[1]["rect"] == [0, 0, 612.0, 792.0]


def test_cut_per_arm():
    assert F.KEEP == {"ffdnet_l": 0.3, "ffdnet_s": 0.3, "ffdetr": 0.4} and F.LOW < min(F.KEEP.values())


def test_numpy_numbers_become_plain():
    import json
    import numpy as np
    f = F.to_fields([(np.int64(1), np.float32(0.5), np.float32(0.1), 0.1, 0.2, 0.2)], (612.0, 792.0))
    json.dumps(f)
    assert f[0]["kind"] == "choice" and type(f[0]["rect"][0]) is float
