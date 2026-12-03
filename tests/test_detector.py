import numpy as np
from PIL import Image

from ocr_service.detection import Region, full_page
from ocr_service.detection.edgetpu import EdgeTpuDetector
from ocr_service.detection.postprocess import prob_map_to_regions


def _det(tmp_path):
    d = EdgeTpuDetector.__new__(EdgeTpuDetector)
    d.cfg = None
    d.model_path = str(tmp_path / "m.tflite")
    d.input_size = 736
    d._input_hw = (736, 736)
    d._interpreter = None
    d._input_details = None
    d._output_details = None
    return d


def test_full_page_fallback(tmp_path):
    d = _det(tmp_path)
    img = Image.new("RGB", (100, 50))
    regions = d.detect(img)
    assert len(regions) == 1
    assert regions[0].bbox == [0, 0, 100, 50]
    assert regions[0].source == "fullpage"


def test_postprocess_boxes_reading_order(tmp_path):
    # probability map with two blobs (top-left and bottom-right)
    prob = np.zeros((32, 32), dtype=np.float32)
    prob[2:8, 2:10] = 0.9
    prob[20:30, 20:30] = 0.9
    regions = prob_map_to_regions(prob, 100, 100, 0.35)
    assert len(regions) == 2
    assert regions[0].bbox[1] < regions[1].bbox[1]  # sorted by y then x
    assert regions[0].source == "detector"


def test_prob_map_layouts_accepted():
    prob = np.zeros((32, 32), dtype=np.float32)
    prob[2:8, 2:10] = 0.9
    for variant in (prob, prob[..., np.newaxis], prob[np.newaxis, ...],
                    prob[np.newaxis, ..., np.newaxis]):
        regions = prob_map_to_regions(variant, 100, 100, 0.35)
        assert regions and regions[0].source == "detector"
