"""Nutrient's detect_forms JSON into the key's shape (eval/benchmark_nutrient.py, 2026-11-05). The SDK runs in its
own venv; the conversion needs none of it. The reply's shape is the SDK's (elements / fields / bounds, metadata dpi),
as Nutrient's proof of concept reads it."""
import benchmark_nutrient as N


def test_pixels_at_the_models_dpi_to_points():
    result = {"metadata": [{"pageNumber": 1, "dpiX": 200, "dpiY": 200}],
              "elements": [{"pageNumber": 1, "fields": [
                  {"fieldType": "Text", "confidence": 0.93671, "bounds": {"x": 200, "y": 400, "width": 1000, "height": 50}},
                  {"fieldType": "Checkbox", "confidence": 0.4, "bounds": {"x": 0, "y": 0, "width": 40, "height": 40}},
                  {"fieldType": "Signature", "confidence": 0.8, "bounds": {"x": 0, "y": 0, "width": 10, "height": 10}},
                  {"fieldType": "Other", "confidence": 0.8, "bounds": {"x": 0, "y": 0, "width": 10, "height": 10}}]}]}
    f = N.to_fields(result)
    assert f[0] == {"id": "n0", "kind": "text", "score": 0.9367, "rect": [72.0, 144.0, 432.0, 162.0]}
    assert [x["kind"] for x in f] == ["text", "choice", "printed", "text"]
    assert N.to_fields(result, (10.0, 20.0))[1]["rect"] == [10.0, 20.0, 24.4, 34.4]
    assert N.KEEP == 0.5
