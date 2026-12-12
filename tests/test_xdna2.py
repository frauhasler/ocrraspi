"""XDNA2 backend tests (issue #27).

Contract tests run everywhere with a mocked onnxruntime (no NPU needed).
The real-hardware test is behind the `integration` marker.
"""
import sys
import types

import numpy as np
import pytest
from PIL import Image

from ocr_service.config import Config


class _FakeTensor:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class FakeOnnxRuntime(types.SimpleNamespace):
    """Minimal onnxruntime stand-in: echoes a prob map for a blob input."""

    class InferenceSession:
        active_providers = ["VitisAIExecutionProvider", "CPUExecutionProvider"]

        def __init__(self, path, providers=None):
            self.path = path
            self.requested = providers or []

        def get_providers(self):
            return type(self).active_providers

        def get_inputs(self):
            return [_FakeTensor("input", [1, 3, 32, 32])]

        def get_outputs(self):
            return [_FakeTensor("prob", [1, 1, 32, 32])]

        def run(self, names, feed):
            arr = feed["input"]  # NCHW
            h, w = arr.shape[2], arr.shape[3]
            prob = np.zeros((1, 1, h, w), dtype=np.float32)
            prob[0, 0, 4:12, 4:16] = 0.9  # one bright blob
            return [prob]


@pytest.fixture()
def fake_ort(monkeypatch):
    mod = FakeOnnxRuntime()
    monkeypatch.setitem(sys.modules, "onnxruntime", mod)
    return mod


def _image():
    return Image.new("RGB", (200, 100), "white")


def _assert_contract(regions, image):
    assert regions, "backend must return at least one region"
    w, h = image.size
    for r in regions:
        x1, y1, x2, y2 = r.bbox
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        assert r.source in ("detector", "fullpage")


def test_xdna2_contract_with_fake_runtime(fake_ort, tmp_path):
    from ocr_service.detection.xdna2 import Xdna2Detector
    model = tmp_path / "dbnet.onnx"
    model.write_bytes(b"fake-onnx")
    det = Xdna2Detector(Config(), model_path=str(model))
    assert det.available() is True
    img = _image()
    regions = det.detect(img)
    _assert_contract(regions, img)
    assert regions[0].source == "detector"


def test_xdna2_input_hw_from_session(fake_ort, tmp_path):
    from ocr_service.detection.xdna2 import Xdna2Detector
    model = tmp_path / "dbnet.onnx"
    model.write_bytes(b"fake-onnx")
    det = Xdna2Detector(Config(), model_path=str(model))
    assert det._input_hw == (32, 32)  # dynamic, from session input shape
    arr = det._preprocess(_image())
    assert arr.shape == (1, 3, 32, 32)  # NCHW
    assert arr.dtype == np.float32


def test_xdna2_unavailable_when_provider_falls_back(monkeypatch, tmp_path):
    """ORT without VitisAI EP silently uses CPU -> backend must disable."""
    FakeOnnxRuntime.InferenceSession.active_providers = ["CPUExecutionProvider"]
    try:
        mod = FakeOnnxRuntime()
        monkeypatch.setitem(sys.modules, "onnxruntime", mod)
        from ocr_service.detection.xdna2 import Xdna2Detector
        model = tmp_path / "dbnet.onnx"
        model.write_bytes(b"fake-onnx")
        det = Xdna2Detector(Config(), model_path=str(model))
        assert det.available() is False
        assert det.detect(_image())[0].source == "fullpage"
    finally:
        FakeOnnxRuntime.InferenceSession.active_providers = [
            "VitisAIExecutionProvider", "CPUExecutionProvider"]


def test_xdna2_unavailable_without_onnxruntime(monkeypatch, tmp_path):
    # a None entry in sys.modules makes `import onnxruntime` raise ImportError
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    from ocr_service.detection.xdna2 import Xdna2Detector
    det = Xdna2Detector(Config(), model_path=str(tmp_path / "dbnet.onnx"))
    assert det.available() is False
    assert det.detect(_image())[0].source == "fullpage"


def test_xdna2_unavailable_without_model(fake_ort, tmp_path):
    from ocr_service.detection.xdna2 import Xdna2Detector
    det = Xdna2Detector(Config(), model_path=str(tmp_path / "missing.onnx"))
    assert det.available() is False


def test_xdna2_model_from_config(fake_ort, tmp_path):
    from ocr_service.detection.xdna2 import Xdna2Detector
    model = tmp_path / "dbnet.onnx"
    model.write_bytes(b"fake-onnx")
    cfg = Config()
    cfg.models["xdna2"] = str(model)
    det = Xdna2Detector(cfg)
    assert det.available() is True


def test_postoutput_sigmoid_and_clip():
    from ocr_service.detection.xdna2 import Xdna2Detector
    logits = np.array([[[-2.0, 0.0], [2.0, 8.0]]], dtype=np.float32)
    prob = Xdna2Detector._postprocess_output(logits)
    assert prob.shape == (2, 2)
    assert 0.0 <= prob.min() and prob.max() <= 1.0
    assert abs(prob[0, 1] - 0.5) < 1e-6
    # an already-normalized map passes through untouched
    m = np.full((4, 4), 0.7, dtype=np.float32)
    assert np.allclose(Xdna2Detector._postprocess_output(m[None, None]), 0.7)


@pytest.mark.integration
def test_xdna2_real_npu():
    """Needs a Ryzen AI NPU + Ryzen AI SW + models/dbnet_xdna2.onnx."""
    from ocr_service.detection.xdna2 import Xdna2Detector
    det = Xdna2Detector(Config())
    if not det.available():
        pytest.skip("no XDNA2 NPU / VitisAI EP / model on this machine")
    regions = det.detect(_image())
    assert regions  # contract holds on real hardware too
