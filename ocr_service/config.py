"""Typed, validated configuration (issue #19).

Single source of defaults: this model. config.yaml is merged on top, then
environment variables (prefix OCRRASPI_, e.g. OCRRASPI_PORT) override via
pydantic-settings. Invalid values fail fast at startup with a clear
ValidationError instead of being silently coerced.
"""
import logging
import os
from pathlib import Path
from typing import Dict, Literal

import yaml
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CONFIG_PATH = "config.yaml"

DEFAULT_MODELS: Dict[str, str] = {
    # per-backend model paths (formats differ per accelerator, issue #25)
    "edgetpu": "models/dbnet_int8_edgetpu.tflite",
    "xdna2": "models/dbnet_xdna2.onnx",
    "vulkan": "models/dbnet_ncnn.param",
}

VALID_ACCELERATORS = ("auto", "edgetpu", "xdna2", "vulkan", "cpu")
VALID_OUTPUT_MODES = ("text", "json")
VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class Config(BaseSettings):
    """Runtime configuration. Env overrides: OCRRASPI_<UPPER_FIELD>."""

    model_config = SettingsConfigDict(env_prefix="OCRRASPI_", extra="ignore")

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings,
                                    env_settings, dotenv_settings,
                                    file_secret_settings):
        # precedence: environment (OCRRASPI_*) > init kwargs (= config.yaml
        # values passed by load_config) > field defaults. Without this,
        # constructor kwargs would silently win over env overrides.
        return (env_settings, init_settings, dotenv_settings,
                file_secret_settings)

    host: str = "0.0.0.0"
    port: int = Field(8000, ge=1, le=65535)
    languages: str = "deu+eng"
    output_mode: Literal["text", "json"] = "text"
    output_dir: str = "./output"
    max_upload_mb: int = Field(25, gt=0)
    pdf_scale: float = Field(2.5, gt=0)
    max_workers: int = Field(2, ge=1)  # concurrent OCR worker threads (issue #20)
    rate_limit_enabled: bool = False
    rate_limit_ocr_per_minute: int = Field(10, gt=0)
    rate_limit_ocr_per_hour: int = Field(100, gt=0)
    accelerator: Literal["auto", "edgetpu", "xdna2", "vulkan", "cpu"] = "auto"
    models: Dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_MODELS))
    detector_input_size: int = Field(736, gt=0)
    preprocess: bool = False         # auto-rotate (OSD) + deskew before OCR (issue #21)
    preprocess_denoise: bool = False  # additionally denoise + CLAHE (slow, for photos)
    # -- TLS / HTTPS (issue #41): keystore stays a local PKCS#12 file --
    tls_enabled: bool = False
    tls_port: int = Field(8443, ge=1, le=65535)
    tls_keystore: str = "certs/ocrraspi.p12"
    tls_keystore_password: SecretStr = SecretStr("")  # env: OCRRASPI_TLS_KEYSTORE_PASSWORD
    tls_min_version: str = "TLSv1.2"  # TLSv1.2 | TLSv1.3
    tls_only: bool = False  # true: disable the plain HTTP listener
    log_level: str = "INFO"

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_model_path(cls, data):
        if ((isinstance(data, dict) and "model_path" in data)
                or "OCRRASPI_MODEL_PATH" in os.environ):
            raise ValueError(
                "model_path was removed in v0.5.0; use models.<backend> "
                "(for example models.edgetpu) instead")
        return data

    @field_validator("languages")
    @classmethod
    def _validate_languages(cls, v: str) -> str:
        v = v.strip()
        if not v or not all(part.strip() for part in v.split("+")):
            raise ValueError("languages must be '+'-separated, non-empty names")
        return v

    @field_validator("models")
    @classmethod
    def _validate_models(cls, v: Dict[str, str]) -> Dict[str, str]:
        merged = dict(DEFAULT_MODELS)
        merged.update(v or {})
        unknown = set(merged) - {"edgetpu", "xdna2", "vulkan"}
        if unknown:
            raise ValueError(f"unknown model keys {sorted(unknown)}; "
                             f"valid: edgetpu, xdna2, vulkan")
        return merged

    @field_validator("tls_min_version")
    @classmethod
    def _validate_tls_min_version(cls, v: str) -> str:
        v = v.strip()
        if v not in ("TLSv1.2", "TLSv1.3"):
            raise ValueError("tls_min_version must be TLSv1.2 or TLSv1.3")
        return v

    @field_validator("tls_only")
    @classmethod
    def _validate_tls_only(cls, v: bool, info) -> bool:
        if v and not info.data.get("tls_enabled"):
            raise ValueError("tls_only requires tls_enabled: true")
        return v

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        v = v.strip().upper()
        if v not in VALID_LOG_LEVELS:
            raise ValueError(f"log_level must be one of {VALID_LOG_LEVELS}")
        return v

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def load_config(path: str = DEFAULT_CONFIG_PATH) -> Config:
    """yaml file -> env overrides (OCRRASPI_*) -> validated Config."""
    data: Dict = {}
    p = Path(path)
    if p.exists():
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: config must be a mapping")
    # merge models so the yaml only needs to list overrides (keep defaults)
    models = dict(DEFAULT_MODELS)
    models.update((data.get("models") or {}))
    data["models"] = models
    return Config(**data)  # env vars apply automatically; raises on invalid


def setup_logging(cfg: Config) -> None:
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
