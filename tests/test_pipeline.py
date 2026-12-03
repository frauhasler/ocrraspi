from unittest.mock import patch

from ocr_service.config import Config
from ocr_service.detection import Region
from ocr_service.detection.cpu import CpuFallbackDetector
from ocr_service.pipeline import OcrPipeline


class FakeAcceleratorDetector:
    """Contract-shaped fake used instead of patching class internals."""
    name = "fake"

    def available(self):
        return False

    def detect(self, image, threshold=0.35):
        return [Region(bbox=[0, 0, image.size[0], image.size[1]],
                        source="fullpage")]


def _fake_recognize(image, bbox, languages="deu+eng", padding=4):
    return {"text": "BEISPIEL TEXT 123", "confidence": 88.5}


def test_run_image_with_injected_detector():
    with patch("ocr_service.pipeline.recognize_region", _fake_recognize):
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (50, 20), "white").save(buf, format="PNG")
        pipe = OcrPipeline(Config(), detector=FakeAcceleratorDetector())
        result = pipe.run("test.png", buf.getvalue())
    assert result["meta"]["engine"] == "tesseract"
    assert result["pages"][0]["text"] == "BEISPIEL TEXT 123"
    assert result["pages"][0]["regions"][0]["confidence"] == 88.5


def test_engine_names_active_backend():
    pipe = OcrPipeline(Config(), detector=CpuFallbackDetector(Config()))
    assert pipe.engine() == "cpu+tesseract"


def test_unsupported_type():
    with patch("ocr_service.pipeline.recognize_region", _fake_recognize):
        pipe = OcrPipeline(Config(), detector=CpuFallbackDetector(Config()))
        try:
            pipe.run("file.xyz", b"x")
            assert False, "expected ValueError"
        except ValueError:
            pass
