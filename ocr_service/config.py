import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import yaml

DEFAULT_CONFIG_PATH = "config.yaml"

DEFAULT_MODELS: Dict[str, str] = {
    # per-backend model paths (formats differ per accelerator, issue #25)
    "edgetpu": "models/dbnet_int8_edgetpu.tflite",
    # "xdna2":  "models/dbnet_xdna2.onnx",    # issue #27
    # "vulkan": "models/dbnet_ncnn.param",    # issue #28
}


@dataclass
class Config:
    host: str = "0.0.0.0"
    port: int = 8000
    languages: str = "deu+eng"
    output_mode: str = "text"  # "text" | "json"
    output_dir: str = "./output"
    max_upload_mb: int = 25
    pdf_scale: float = 2.5
    accelerator: str = "auto"  # auto|edgetpu|xdna2|vulkan|cpu
    models: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODELS))
    model_path: str = "models/dbnet_int8_edgetpu.tflite"  # legacy: edgetpu model
    detector_input_size: int = 736
    log_level: str = "INFO"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def load_config(path: str = DEFAULT_CONFIG_PATH) -> Config:
    cfg = Config()
    p = Path(path)
    if p.exists():
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        for k, v in data.items():
            if hasattr(cfg, k) and v is not None:
                if k == "models" and isinstance(v, dict):
                    cfg.models = {**cfg.models, **v}
                else:
                    setattr(cfg, k, v)
    # environment overrides: OCRRASPI_<UPPER_KEY>
    for k in list(vars(cfg).keys()):
        env = os.environ.get("OCRRASPI_" + k.upper())
        if env is None:
            continue
        cur = getattr(cfg, k)
        if isinstance(cur, dict):
            continue  # dict overrides only via config.yaml
        try:
            if isinstance(cur, bool):
                setattr(cfg, k, env.lower() in ("1", "true", "yes"))
            else:
                setattr(cfg, k, type(cur)(env))
        except (TypeError, ValueError):
            logging.getLogger(__name__).warning("Invalid env override %s=%s", k, env)
    return cfg


def setup_logging(cfg: Config) -> None:
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
