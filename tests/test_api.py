from unittest.mock import patch
import io
from PIL import Image
from fastapi.testclient import TestClient

from ocr_service.api import create_app
from ocr_service.config import Config

def _client():
    cfg = Config()
    cfg.model_path = "models/does-not-exist.tflite"
    app = create_app(cfg)
    return TestClient(app)

def _png():
    buf = io.BytesIO()
    Image.new("RGB", (60, 20), "white").save(buf, format="PNG")
    return buf.getvalue()

def test_health():
    with patch("ocr_service.api.tesseract_available", return_value=True):
        c = _client()
        r = c.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok" and "engine" in body

def test_ocr_rejects_bad_type():
    with patch("ocr_service.api.tesseract_available", return_value=True):
        c = _client()
        r = c.post("/ocr", files={"file": ("a.xyz", b"data", "application/octet-stream")})
        assert r.status_code == 400

def test_ocr_endpoint_mocked():
    fake = {"pages": [{"page": 1, "text": "OK", "regions": []}],
            "meta": {"source": "a.png", "engine": "tesseract", "languages": "deu+eng", "duration_ms": 1.0}}
    with patch("ocr_service.api.tesseract_available", return_value=True), \
         patch("ocr_service.api.OcrPipeline.run", return_value=fake):
        c = _client()
        r = c.post("/ocr?output_mode=text", files={"file": ("a.png", _png(), "image/png")})
        assert r.status_code == 200
        assert "OK" in r.text
