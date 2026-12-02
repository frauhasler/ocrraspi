"""Google Coral Edge TPU / USB accelerator backend (tflite_runtime + libedgetpu).

Works on any architecture with a USB Coral (aarch64, AMD64, ...). The library
is built from source by scripts/install.sh (see issues #9-#14) and loaded via
LD_LIBRARY_PATH; tflite_runtime is installed from Google's coral package index.
"""
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from ocr_service.detection.base import BaseDetector, Region
from ocr_service.detection.postprocess import prob_map_to_regions

logger = logging.getLogger(__name__)

DELEGATE_LIB = "libedgetpu.so.1"


class EdgeTpuDetector(BaseDetector):
    """Text detection on the Edge TPU with a quantized .tflite model."""

    name = "edgetpu"

    def __init__(self, config=None, model_path: Optional[str] = None,
                 input_size: int = 736):
        resolved = model_path
        if resolved is None and config is not None:
            models = getattr(config, "models", None) or {}
            resolved = models.get("edgetpu") or getattr(config, "model_path", None)
        super().__init__(config, resolved)
        self.input_size = input_size or getattr(config, "detector_input_size", 736)
        self._interpreter = None
        self._input_details = None
        self._output_details = None
        self._input_hw = (self.input_size, self.input_size)
        if config is not None:
            # eager init keeps the old TextDetector behaviour (init at startup)
            self.load()

    # -- BaseDetector contract ---------------------------------------------
    def available(self) -> bool:
        return self._interpreter is not None

    def load(self) -> None:
        if self._interpreter is not None:
            return
        if not self.model_path or not Path(self.model_path).exists():
            logger.warning("Edge TPU model %s not found, backend disabled",
                           self.model_path)
            return
        try:
            from tflite_runtime.interpreter import Interpreter, load_delegate
        except ImportError:
            logger.warning("tflite_runtime not installed (needs Google's index: "
                           "pip install --extra-index-url "
                           "https://google-coral.github.io/py-repo/ tflite_runtime)")
            return
        try:
            delegate = load_delegate(DELEGATE_LIB)
        except Exception as exc:
            logger.warning("No Edge TPU device/library (%s), backend disabled", exc)
            return
        try:
            self._interpreter = Interpreter(
                model_path=self.model_path, experimental_delegates=[delegate])
            self._interpreter.allocate_tensors()
            self._input_details = self._interpreter.get_input_details()
            self._output_details = self._interpreter.get_output_details()
            shape = self._input_details[0].get("shape")
            if shape and len(shape) == 4 and shape[1] and shape[2]:
                # dynamic model I/O instead of a hardcoded input size
                self._input_hw = (int(shape[1]), int(shape[2]))
            logger.info("Edge TPU detector loaded: %s, input %s",
                        self.model_path, self._input_hw)
        except Exception as exc:
            logger.warning("Edge TPU init failed (%s), backend disabled", exc)
            self._interpreter = None

    def infer(self, image: Image.Image) -> Optional[np.ndarray]:
        if self._interpreter is None:
            return None
        t0 = time.perf_counter()
        arr = self._preprocess(image)
        self._interpreter.set_tensor(self._input_details[0]["index"], arr)
        self._interpreter.invoke()
        raw = self._interpreter.get_tensor(self._output_details[0]["index"])
        logger.debug("TPU inference took %.1f ms", (time.perf_counter() - t0) * 1000)
        return self._postprocess_output(raw)

    # -- helpers ------------------------------------------------------------
    def _preprocess(self, image: Image.Image) -> np.ndarray:
        h, w = self._input_hw
        img = image.convert("RGB").resize((w, h), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        details = self._input_details[0]
        if details["dtype"] == np.uint8:
            scale, zero = details.get("quantization", (None, None))
            if scale:
                q = np.clip(np.round(arr / 255.0 / float(scale) + float(zero)),
                            0, 255).astype(np.uint8)
            else:  # legacy: unsigned 0..255 input
                q = np.clip(np.round(arr / 127.5 + 127.5), 0, 255).astype(np.uint8)
            return q[np.newaxis, ...]
        # float input, normalized to [-1, 1]
        arr = (arr / 127.5 - 1.0).astype(np.float32)
        return arr[np.newaxis, ...]

    def _postprocess_output(self, raw: np.ndarray) -> np.ndarray:
        if np.issubdtype(raw.dtype, np.floating):
            return raw
        from ocr_service.detection.postprocess import dequantize
        return dequantize(raw, self._output_details[0])

    def _postprocess(self, prob, orig_w, orig_h, threshold=0.35):
        """Backward-compatible wrapper used by older tests."""
        return prob_map_to_regions(prob, orig_w, orig_h, threshold)


# Backward-compatible name (old code imported TextDetector from detector.py)
TextDetector = EdgeTpuDetector
