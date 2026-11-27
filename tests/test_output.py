import json
from ocr_service.output import format_json, format_text, save_result

PAGES = [
    {"page": 1, "text": "Hallo Welt", "regions": [{"bbox": [0,0,10,10], "text": "Hallo Welt", "confidence": 90.0}]},
    {"page": 2, "text": "Zweite Seite", "regions": []},
]

def test_format_text():
    txt = format_text(PAGES)
    assert "Hallo Welt" in txt and "Zweite Seite" in txt
    assert txt.count("\f") == 1

def test_format_json():
    body = format_json(PAGES, {"engine": "tesseract"})
    assert body["pages"][0]["page"] == 1
    assert body["pages"][0]["regions"][0]["bbox"] == [0, 0, 10, 10]
    assert body["meta"]["engine"] == "tesseract"

def test_save_result(tmp_path):
    p = save_result(json.dumps({"a": 1}), str(tmp_path), "scan file (1).png", "json")
    assert p.exists() and p.suffix == ".json"
    p2 = save_result("text", str(tmp_path), "x.png", "text")
    assert p2.exists() and p2.suffix == ".txt"
