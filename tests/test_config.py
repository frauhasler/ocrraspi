"""Config loading & validation tests (issue #19)."""
import pytest
from pydantic import ValidationError

from ocr_service.config import Config, load_config


def test_defaults():
    cfg = Config()
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 8000
    assert cfg.output_mode == "text"
    assert cfg.accelerator == "auto"
    assert cfg.models["edgetpu"] == "models/dbnet_int8_edgetpu.tflite"
    assert cfg.max_upload_bytes == 25 * 1024 * 1024
    assert cfg.rate_limit_enabled is False
    assert cfg.rate_limit_ocr_per_minute == 10
    assert cfg.rate_limit_ocr_per_hour == 100
    assert not hasattr(cfg, "model_path")


def test_yaml_overrides(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("port: 9000\noutput_mode: json\nmodels:\n  edgetpu: custom.tflite\n",
                 encoding="utf-8")
    cfg = load_config(str(p))
    assert cfg.port == 9000
    assert cfg.output_mode == "json"
    assert cfg.models["edgetpu"] == "custom.tflite"


def test_models_defaults_survive_partial_yaml(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("models:\n  vulkan: x.param\n", encoding="utf-8")
    cfg = load_config(str(p))
    assert cfg.models["vulkan"] == "x.param"
    assert cfg.models["edgetpu"] == "models/dbnet_int8_edgetpu.tflite"


def test_env_override(monkeypatch):
    monkeypatch.setenv("OCRRASPI_PORT", "9001")
    monkeypatch.setenv("OCRRASPI_ACCELERATOR", "cpu")
    cfg = Config()
    assert cfg.port == 9001
    assert cfg.accelerator == "cpu"


def test_env_beats_yaml(tmp_path, monkeypatch):
    p = tmp_path / "config.yaml"
    p.write_text("port: 9000\n", encoding="utf-8")
    monkeypatch.setenv("OCRRASPI_PORT", "9002")
    cfg = load_config(str(p))
    assert cfg.port == 9002


@pytest.mark.parametrize("bad", [
    {"output_mode": "html"},
    {"accelerator": "cuda"},
    {"port": 0},
    {"port": 70000},
    {"max_upload_mb": -1},
    {"rate_limit_ocr_per_minute": 0},
    {"rate_limit_ocr_per_hour": -1},
    {"pdf_scale": 0},
    {"log_level": "LOUD"},
    {"languages": ""},
    {"languages": "+"},
    {"models": {"cuda": "x.tflite"}},
])
def test_invalid_values_fail_fast(bad):
    with pytest.raises(Exception):
        Config(**bad)


def test_missing_yaml_file_uses_defaults(tmp_path):
    cfg = load_config(str(tmp_path / "nope.yaml"))
    assert cfg.port == 8000


def test_legacy_model_path_constructor_is_rejected():
    with pytest.raises(ValidationError, match="models.edgetpu"):
        Config(model_path="legacy.tflite")


def test_legacy_model_path_yaml_is_rejected(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("model_path: legacy.tflite\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="models.edgetpu"):
        load_config(str(p))


def test_legacy_model_path_env_is_rejected(monkeypatch):
    monkeypatch.setenv("OCRRASPI_MODEL_PATH", "legacy.tflite")
    with pytest.raises(ValidationError, match="models.edgetpu"):
        Config()
