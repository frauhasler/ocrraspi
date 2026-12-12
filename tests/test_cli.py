"""CLI tests (issue #24)."""
from unittest.mock import patch

from ocr_service.cli import build_parser, load_runtime_config, main


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert args.config == "config.yaml"
    assert args.host is None
    assert args.port is None
    assert args.log_level is None


def test_parser_overrides():
    args = build_parser().parse_args(
        ["--config", "c.yaml", "--host", "127.0.0.1", "--port", "9000",
         "--log-level", "DEBUG"])
    assert args.config == "c.yaml"
    assert args.host == "127.0.0.1"
    assert args.port == 9000
    assert args.log_level == "DEBUG"


def test_invalid_log_level_rejected():
    import pytest
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--log-level", "LOUD"])


def test_runtime_config_from_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("port: 9001\nlog_level: WARNING\n", encoding="utf-8")
    args = build_parser().parse_args(["--config", str(p)])
    cfg = load_runtime_config(args)
    assert cfg.port == 9001
    assert cfg.log_level == "WARNING"


def test_cli_overrides_beat_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("port: 9001\n", encoding="utf-8")
    args = build_parser().parse_args(["--config", str(p), "--port", "9002",
                                      "--host", "127.0.0.1"])
    cfg = load_runtime_config(args)
    assert cfg.port == 9002
    assert cfg.host == "127.0.0.1"


def test_main_runs_uvicron_with_config(tmp_path, monkeypatch):
    p = tmp_path / "c.yaml"
    p.write_text("port: 9101\n", encoding="utf-8")
    # keep the app cheap: no model, cpu detector fallback
    monkeypatch.setenv("OCRRASPI_MODEL_PATH", "models/does-not-exist.tflite")
    captured = {}

    import ocr_service.cli as cli

    def fake_run(app, host=None, port=None, log_level=None):
        captured["host"], captured["port"] = host, port

    with patch.object(cli.uvicorn, "run", fake_run), \
         patch.object(cli.uvicorn, "Config", create=True):
        # uvicorn.run is patched; ensure the import inside main() succeeds
        rc = main(["--config", str(p), "--host", "127.0.0.1"])
    assert rc == 0
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 9101
