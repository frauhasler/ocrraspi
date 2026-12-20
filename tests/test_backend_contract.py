"""Backend contract tests (issue #25).

The same assertions must hold for EVERY detection backend: same input ->
same region structure, backend-independent. The Edge TPU path is exercised
against a mocked tflite_runtime interpreter so these tests run on any
machine (AMD64 CI included) without hardware.
"""
import sys
import types

import numpy as np
import pytest
from PIL import Image

from ocr_service.config import Config


class FakeTfliteRuntime(types.SimpleNamespace):
    """Minimal tflite_runtime stand-in: echoes a prob map for a blob input."""

    class Interpreter:
        def __init__(self, model_path=None, experimental_delegates=None):
            self.model_path = model_path
            self.delegates = experimental_delegates
            self.input_details = [{"index": 0, "shape": [1, 32, 32, 3],
                                   "dtype": np.uint8,
                                   "quantization": (1.0 / 255.0, 0)}]
            self.output_details = [{"index": 1, "shape": [1, 32, 32, 1],
                                   "dtype": np.float32}]

        def allocate_tensors(self):
            pass

        def get_input_details(self):
            return self.input_details

        def get_output_details(self):
            return self.output_details

        def set_tensor(self, idx, arr):
            self._arr = arr

        def invoke(self):
            # prob map with one bright blob in the upper left
            prob = np.zeros((32, 32, 1), dtype=np.float32)
            prob[4:12, 4:16] = 0.9
            self._prob = prob

        def get_tensor(self, idx):
            return self._prob

    @staticmethod
    def load_delegate(lib):
        return object()  # "delegate" always loads in the fake


@pytest.fixture()
def fake_tflite(monkeypatch):
    mod = FakeTfliteRuntime()
    monkeypatch.setitem(sys.modules, "tflite_runtime", mod)
    monkeypatch.setitem(sys.modules, "tflite_runtime.interpreter", mod)
    return mod


def _image():
    return Image.new("RGB", (200, 100), "white")


def _assert_contract(regions, image):
    """Everything every backend must guarantee."""
    assert regions, "backend must return at least one region"
    w, h = image.size
    for r in regions:
        x1, y1, x2, y2 = r.bbox
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        assert r.source in ("detector", "fullpage")
    # reading order
    ys = [(r.bbox[3] - r.bbox[1]) and r.bbox[1] for r in regions]
    assert ys == sorted(ys) or len(regions) == 1


def test_edgetpu_contract_with_fake_runtime(fake_tflite, tmp_path):
    from ocr_service.detection.edgetpu import EdgeTpuDetector
    model = tmp_path / "m.tflite"
    model.write_bytes(b"fake-model")
    det = EdgeTpuDetector(Config(), model_path=str(model))
    assert det.available() is True
    img = _image()
    regions = det.detect(img)
    _assert_contract(regions, img)
    assert regions[0].source == "detector"


def test_edgetpu_model_from_config(fake_tflite, tmp_path):
    from ocr_service.detection.edgetpu import EdgeTpuDetector
    model = tmp_path / "m.tflite"
    model.write_bytes(b"fake-model")
    cfg = Config()
    cfg.models["edgetpu"] = str(model)
    det = EdgeTpuDetector(cfg)
    assert det.available() is True
    assert det.model_path == str(model)


def test_edgetpu_unavailable_without_runtime(tmp_path):
    # real environment has no tflite_runtime on CI; construct directly
    from ocr_service.detection.edgetpu import EdgeTpuDetector
    det = EdgeTpuDetector.__new__(EdgeTpuDetector)
    det.cfg, det.model_path = None, str(tmp_path / "m.tflite")
    det.input_size, det._input_hw = 736, (736, 736)
    det._interpreter = det._input_details = det._output_details = None
    assert det.available() is False
    assert det.detect(_image())[0].source == "fullpage"


def test_cpu_contract():
    from ocr_service.detection.cpu import CpuFallbackDetector
    det = CpuFallbackDetector(Config())
    assert det.available() is True
    img = _image()
    regions = det.detect(img)
    _assert_contract(regions, img)
    assert regions[0].bbox == [0, 0, 200, 100]


def test_preprocess_quantization_matches_details(fake_tflite, tmp_path):
    import numpy as np
    from ocr_service.detection.edgetpu import EdgeTpuDetector
    model = tmp_path / "m.tflite"
    model.write_bytes(b"fake-model")
    det = EdgeTpuDetector(Config(), model_path=str(model))
    assert det._input_hw == (32, 32)  # dynamic, from input_details
    arr = det._preprocess(_image())
    assert arr.shape == (1, 32, 32, 3)
    assert arr.dtype == np.uint8
