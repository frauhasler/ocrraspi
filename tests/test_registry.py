from ocr_service.config import Config
from ocr_service.detection.cpu import CpuFallbackDetector
from ocr_service.detection.registry import BACKENDS, PRIORITY, create_detector, probe_backends


def test_registry_contains_all_backends():
    assert PRIORITY == ["edgetpu", "xdna2", "vulkan", "cpu"]
    assert set(PRIORITY) == set(BACKENDS)


def test_auto_falls_back_to_cpu():
    cfg = Config()
    cfg.model_path = "models/does-not-exist.tflite"
    cfg.models = {"edgetpu": "models/does-not-exist.tflite"}
    det = create_detector(cfg)
    assert det.name == "cpu"
    assert det.available() is True


def test_explicit_cpu_choice():
    det = create_detector(Config(accelerator="cpu"))
    assert isinstance(det, CpuFallbackDetector)


def test_probe_backends_never_raises_and_reports_all():
    cfg = Config()
    cfg.model_path = "models/does-not-exist.tflite"
    cfg.models = {"edgetpu": "models/does-not-exist.tflite"}
    report = probe_backends(cfg)
    names = {r["name"] for r in report}
    assert names == {"edgetpu", "xdna2", "vulkan", "cpu"}
    cpu = next(r for r in report if r["name"] == "cpu")
    assert cpu["available"] is True
    edgetpu = next(r for r in report if r["name"] == "edgetpu")
    assert edgetpu["available"] is False  # model missing


def test_unknown_backend_falls_back():
    det = create_detector(Config(accelerator="does-not-exist"))
    assert det.name == "cpu"
