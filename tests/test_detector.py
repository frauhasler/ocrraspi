import numpy as np
from PIL import Image
from ocr_service.detector import TextDetector

def _det(tmp_path):
    d = TextDetector.__new__(TextDetector)
    d.model_path = str(tmp_path / "m.tflite")
    d.input_size = 736
    d._interpreter = None
    return d

def test_full_page_fallback(tmp_path):
    d = _det(tmp_path)
    img = Image.new("RGB", (100, 50))
    regions = d.detect(img)
    assert len(regions) == 1
    assert regions[0].bbox == [0, 0, 100, 50]
    assert regions[0].source == "fullpage"

def test_postprocess_boxes_reading_order(tmp_path):
    d = _det(tmp_path)
    # probability map with two blobs (top-left and bottom-right)
    prob = np.zeros((32, 32), dtype=np.float32)
    prob[2:8, 2:10] = 0.9
    prob[20:30, 20:30] = 0.9
    regions = d._postprocess(prob, 100, 100, 0.35)
    assert len(regions) == 2
    # sorted by y then x
    assert regions[0].bbox[1] < regions[1].bbox[1]
    assert regions[0].source == "detector"
