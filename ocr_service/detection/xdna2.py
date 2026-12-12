"""AMD XDNA2 (Ryzen AI NPU) backend: ONNX Runtime + VitisAI execution provider.

Targets Ryzen AI 300 / Ryzen 7000-8000 with NPU. Availability is probed via
the real runtime: onnxruntime must expose VitisAIExecutionProvider AND the
session must actually use it (get_providers()) - without the NPU stack
(Ryzen AI SW, /dev/accel) ORT silently falls back to CPU and the probe
fails, so the backend reports unavailable. No architecture checks anywhere.

Model: DBNet-style text detector as ONNX, quantized for the NPU with
vai_q_onnx (see models/README.md and scripts/get_model.sh).
"""
import logging
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image

from ocr_service.detection.base import BaseDetector

logger = logging.getLogger(__name__)

PROVIDER = "VitisAIExecutionProvider"


class Xdna2Detector(BaseDetector):
    """Text detection on the Ryzen AI NPU with a quantized DBNet ONNX model."""

    name = "xdna2"

    # DBNet/PaddleOCR ImageNet-style normalization; override per model via
    # config models dict is overkill - keep it as class attributes.
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, config=None, model_path: Optional[str] = None,
                 input_size: int = 0):
        resolved = model_path
        if resolved is None and config is not None:
            models = getattr(config, "models", None) or {}
            resolved = models.get("xdna2") or getattr(config, "model_path", None)
        super().__init__(config, resolved)
        self.input_size = input_size or getattr(config, "detector_input_size", 736)
        self._session = None
        self._input_name = None
        self._input_hw = (self.input_size, self.input_size)
        if config is not None:
            self.load()  # eager probe at startup, like the Edge TPU backend

    # -- BaseDetector contract ---------------------------------------------
    def available(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        if self._session is not None:
            return
        if not self.model_path or not Path(self.model_path).exists():
            logger.warning("XDNA2 model %s not found, backend disabled",
                           self.model_path)
            return
        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning("onnxruntime(-vitisai) not installed, XDNA2 disabled")
            return
        try:
            session = ort.InferenceSession(
                str(self.model_path),
                providers=[PROVIDER, "CPUExecutionProvider"])
        except Exception as exc:
            logger.warning("XDNA2 session init failed (%s), backend disabled", exc)
            return
        if PROVIDER not in session.get_providers():
            # ORT fell back to CPU: no NPU / no VitisAI EP on this machine
            logger.warning("VitisAI execution provider not active (no Ryzen AI "
                           "NPU or Ryzen AI SW missing), XDNA2 disabled")
            return
        self._session = session
        self._input_name = session.get_inputs()[0].name
        shape = session.get_inputs()[0].shape
        if isinstance(shape, (list, tuple)) and len(shape) == 4 \
                and all(isinstance(d, int) and d > 0 for d in shape[2:]):
            self._input_hw = (int(shape[2]), int(shape[3]))  # NCHW
        logger.info("XDNA2 detector loaded: %s, input %s (provider active)",
                    self.model_path, self._input_hw)

    def infer(self, image: Image.Image) -> Optional[np.ndarray]:
        if self._session is None:
            return None
        t0 = time.perf_counter()
        arr = self._preprocess(image)
        raw = self._session.run(None, {self._input_name: arr})[0]
        logger.debug("NPU inference took %.1f ms",
                     (time.perf_counter() - t0) * 1000)
        return self._postprocess_output(raw)

    # -- helpers ------------------------------------------------------------
    def _preprocess(self, image: Image.Image) -> np.ndarray:
        h, w = self._input_hw
        img = image.convert("RGB").resize((w, h), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - self.MEAN) / self.STD
        return arr.transpose(2, 0, 1)[np.newaxis, ...]  # HWC -> NCHW

    @staticmethod
    def _postprocess_output(raw: np.ndarray) -> np.ndarray:
        """Squeeze to (H, W); apply sigmoid to raw logits; clip to [0, 1]."""
        arr = np.asarray(raw, dtype=np.float32)
        while arr.ndim > 2:
            arr = arr[0] if arr.shape[0] == 1 else arr[..., 0] if arr.ndim == 3 else arr[0]
        if arr.ndim != 2:  # e.g. (H, W, C) with C>1: take first channel
            arr = arr[..., 0]
        if arr.min() < 0.0 or arr.max() > 1.0:  # raw logits, not a prob map
            arr = 1.0 / (1.0 + np.exp(-arr))
        return np.clip(arr, 0.0, 1.0)
