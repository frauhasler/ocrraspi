"""Vulkan backend tests (issue #28).

Contract tests run everywhere with a mocked ncnn (no GPU needed). The
real-hardware test is behind the `integration` marker.
"""
import sys
import types

import numpy as np
import pytest
from PIL import Image

from ocr_service.config import Config

GPU_COUNT = [1]  # mutable so tests can flip it


class FakeOption:
    def __init__(self):
        self.use_vulkan_compute = False
        self.num_threads = 0


class FakeMat:
    def __init__(self, arr):
        self.arr = np.asarray(arr)

    def as_array(self):
        return self.arr


class FakeExtractor:
    def __init__(self, mat):
        self._mat = mat
        self._input = None

    def input(self, name, mat):
        self._input = mat

    def extract(self, name):
        h = self._input.arr.shape[0] if self._input.arr.ndim == 3 else 32
        w = self._input.arr.shape[1] if self._input.arr.ndim == 3 else 32
        prob = np.zeros((h, w, 1), dtype=np.float32)
        prob[4:12, 4:16, 0] = 0.9  # one bright blob
        return 0, FakeMat(prob)


class FakeNet:
    def __init__(self):
        self.opt = None
        self.param = None
        self.blob = None

    def load_param(self, p):
        self.param = p

    def load_bin(self, b):
        self.blob = b

    def extract(self, mat):
        return FakeExtractor(mat)


@pytest.fixture()
def fake_ncnn(monkeypatch):
    mod = types.SimpleNamespace(
        get_gpu_count=lambda: GPU_COUNT[0],
        Option=FakeOption,
        Mat=FakeMat,
        Net=FakeNet,
    )
    monkeypatch.setitem(sys.modules, "ncnn", mod)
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


def test_vulkan_contract_with_fake_ncnn(fake_ncnn, tmp_path):
    from ocr_service.detection.vulkan import VulkanDetector
    param = tmp_path / "dbnet_ncnn.param"
    param.write_bytes(b"fake-param")
    (tmp_path / "dbnet_ncnn.bin").write_bytes(b"fake-bin")
    # small input so the fake blob survives the resize into image coords
    det = VulkanDetector(Config(), model_path=str(param), input_size=32)
    assert det.available() is True
    assert det._net.opt.use_vulkan_compute is True
    img = _image()
    regions = det.detect(img)
    _assert_contract(regions, img)
    assert regions[0].source == "detector"


def test_vulkan_preprocess_hwc(fake_ncnn, tmp_path):
    from ocr_service.detection.vulkan import VulkanDetector
    param = tmp_path / "dbnet_ncnn.param"
    param.write_bytes(b"p")
    (tmp_path / "dbnet_ncnn.bin").write_bytes(b"b")
    det = VulkanDetector(Config(), model_path=str(param), input_size=32)
    arr = det._preprocess(_image())
    assert arr.shape == (32, 32, 3)  # HWC for ncnn
    assert arr.dtype == np.float32

def test_vulkan_unavailable_without_gpu(monkeypatch, tmp_path):
    GPU_COUNT[0] = 0
    try:
        mod = types.SimpleNamespace(
            get_gpu_count=lambda: 0, Option=FakeOption, Mat=FakeMat,
            Net=FakeNet)
        monkeypatch.setitem(sys.modules, "ncnn", mod)
        from ocr_service.detection.vulkan import VulkanDetector
        param = tmp_path / "dbnet_ncnn.param"
        param.write_bytes(b"p")
        (tmp_path / "dbnet_ncnn.bin").write_bytes(b"b")
        det = VulkanDetector(Config(), model_path=str(param))
        assert det.available() is False
        assert det.detect(_image())[0].source == "fullpage"
    finally:
        GPU_COUNT[0] = 1


def test_vulkan_unavailable_without_model(fake_ncnn, tmp_path):
    from ocr_service.detection.vulkan import VulkanDetector
    det = VulkanDetector(Config(), model_path=str(tmp_path / "missing.param"))
    assert det.available() is False


def test_vulkan_unavailable_without_weights(fake_ncnn, tmp_path):
    from ocr_service.detection.vulkan import VulkanDetector
    param = tmp_path / "dbnet_ncnn.param"
    param.write_bytes(b"p")  # .bin deliberately missing
    det = VulkanDetector(Config(), model_path=str(param))
    assert det.available() is False


def test_vulkan_unavailable_without_ncnn(monkeypatch, tmp_path):
    # a None entry in sys.modules makes `import ncnn` raise ImportError
    monkeypatch.setitem(sys.modules, "ncnn", None)
    from ocr_service.detection.vulkan import VulkanDetector
    param = tmp_path / "dbnet_ncnn.param"
    param.write_bytes(b"p")
    (tmp_path / "dbnet_ncnn.bin").write_bytes(b"b")
    det = VulkanDetector(Config(), model_path=str(param))
    assert det.available() is False


def test_vulkan_model_from_config(fake_ncnn, tmp_path):
    from ocr_service.detection.vulkan import VulkanDetector
    param = tmp_path / "dbnet_ncnn.param"
    param.write_bytes(b"p")
    (tmp_path / "dbnet_ncnn.bin").write_bytes(b"b")
    cfg = Config()
    cfg.models["vulkan"] = str(param)
    det = VulkanDetector(cfg)
    assert det.available() is True


def test_postoutput_sigmoid_and_clip():
    from ocr_service.detection.vulkan import VulkanDetector
    logits = np.array([[[-2.0, 0.0], [2.0, 8.0]]], dtype=np.float32)
    prob = VulkanDetector._postprocess_output(logits)
    assert prob.shape == (2, 2)
    assert 0.0 <= prob.min() and prob.max() <= 1.0
    assert abs(prob[0, 1] - 0.5) < 1e-6
    # HWC prob map with one channel passes through
    m = np.full((4, 4, 1), 0.7, dtype=np.float32)
    assert np.allclose(VulkanDetector._postprocess_output(m), 0.7)


@pytest.mark.integration
def test_vulkan_real_gpu():
    """Needs a Vulkan GPU + pyncnn + models/dbnet_ncnn.{param,bin}."""
    from ocr_service.detection.vulkan import VulkanDetector
    det = VulkanDetector(Config())
    if not det.available():
        pytest.skip("no Vulkan GPU / ncnn / model on this machine")
    regions = det.detect(_image())
    assert regions  # contract holds on real hardware too
