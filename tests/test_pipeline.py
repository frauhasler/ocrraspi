from unittest.mock import patch
from ocr_service.config import Config
from ocr_service.pipeline import OcrPipeline

def _fake_detector_available(self):
    return False

def _fake_detect(self, image, threshold=0.35):
    from ocr_service.detector import Region
    return [Region(bbox=[0, 0, image.size[0], image.size[1]], source="fullpage")]

def _fake_recognize(image, bbox, languages="deu+eng", padding=4):
    return {"text": "BEISPIEL TEXT 123", "confidence": 88.5}

def test_run_image_with_mocks():
    with patch("ocr_service.pipeline.TextDetector.is_available", _fake_detector_available), \
         patch("ocr_service.pipeline.TextDetector.detect", _fake_detect), \
         patch("ocr_service.pipeline.recognize_region", _fake_recognize):
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (50, 20), "white").save(buf, format="PNG")
        pipe = OcrPipeline(Config())
        result = pipe.run("test.png", buf.getvalue())
    assert result["meta"]["engine"] == "tesseract"
    assert result["pages"][0]["text"] == "BEISPIEL TEXT 123"
    assert result["pages"][0]["regions"][0]["confidence"] == 88.5

def test_unsupported_type():
    with patch("ocr_service.pipeline.TextDetector.is_available", _fake_detector_available), \
         patch("ocr_service.pipeline.TextDetector.detect", _fake_detect), \
         patch("ocr_service.pipeline.recognize_region", _fake_recognize):
        pipe = OcrPipeline(Config())
        try:
            pipe.run("file.xyz", b"x")
            assert False, "expected ValueError"
        except ValueError:
            pass
