"""Text region detection, Edge TPU accelerated, with graceful fallback.

Falls back to a single full-page region (classic full-page Tesseract OCR)
if no TPU / model is available or no text regions are found.
"""
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

@dataclass
class Region:
    bbox: List[int]  # [x1, y1, x2, y2] in original image coordinates
    source: str = "detector"  # "detector" | "fullpage"

class TextDetector:
    def __init__(self, model_path: str = "models/dbnet_int8_edgetpu.tflite",
                 input_size: int = 736):
        self.model_path = model_path
        self.input_size = input_size
        self._interpreter = None
        self._input_details = None
        self._output_details = None
        self._init_interpreter()

    def _init_interpreter(self) -> None:
        if not Path(self.model_path).exists():
            logger.warning("Model file %s not found, detector disabled (fallback mode)", self.model_path)
            return
        try:
            try:
                from pycoral.adapters.common import compile_and_delegate, input_size
                # Edge TPU available
                from tflite_runtime.interpreter import Interpreter
            except ImportError:
                from pycoral.adapters import common  # type: ignore
                try:
                    from pycoral.utils.edgetpu import list_edge_tpus
                    if not list_edge_tpus():
                        logger.warning("No Edge TPU device found, detector disabled")
                        return
                except ImportError:
                    logger.warning("pycoral not importable, detector disabled")
                    return
                from tflite_runtime.interpreter import Interpreter
            self._interpreter = Interpreter(
                model_path=self.model_path,
                experimental_delegates=None)
            self._interpreter.allocate_tensors()
            self._input_details = self._interpreter.get_input_details()
            self._output_details = self._interpreter.get_output_details()
            logger.info("Detector model loaded: %s", self.model_path)
        except Exception as exc:  # pragma: no cover - hardware dependent
            logger.warning("Detector init failed (%s), fallback mode", exc)
            self._interpreter = None

    def is_available(self) -> bool:
        return self._interpreter is not None

    def detect(self, image: Image.Image, threshold: float = 0.35) -> List[Region]:
        """Return text regions in reading order (top-to-bottom, left-to-right)."""
        if self._interpreter is None:
            return self.full_page(image)
        w, h = image.size
        arr = self._preprocess(image)
        t0 = time.perf_counter()
        self._interpreter.set_tensor(self._input_details[0]["index"], arr)
        self._interpreter.invoke()
        prob = self._interpreter.get_tensor(self._output_details[0]["index"])
        logger.debug("TPU inference took %.1f ms", (time.perf_counter() - t0) * 1000)
        regions = self._postprocess(prob, w, h, threshold)
        if not regions:
            return self.full_page(image)
        return regions

    @staticmethod
    def full_page(image: Image.Image) -> List[Region]:
        w, h = image.size
        return [Region(bbox=[0, 0, w, h], source="fullpage")]

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        size = self.input_size
        img = image.convert("RGB").resize((size, size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        # simple normalization to [-1, 1] (int8 quantized models expect scale/zero
        # point handling done by the interpreter; use float32 input if supported)
        if self._input_details and self._input_details[0]["dtype"] == np.uint8:
            arr = ((arr / 127.5) + 127.5).astype(np.uint8)
        else:
            arr = (arr / 127.5 - 1.0).astype(np.float32)
        return np.expand_dims(arr, 0)

    @staticmethod
    def _postprocess(prob: np.ndarray, orig_w: int, orig_h: int,
                     threshold: float) -> List[Region]:
        """Threshold probability map, extract axis-aligned boxes, sort in reading order."""
        import cv2
        if prob.ndim == 4:
            prob = prob[0, 0]
        elif prob.ndim == 3:
            prob = prob[0]
        h, w = prob.shape[:2]
        binary = (prob > threshold).astype(np.uint8) * 255
        # upscale to original size for accurate box coordinates
        binary = cv2.resize(binary, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if bw < 5 or bh < 5:  # noise
                continue
            boxes.append([x, y, x + bw, y + bh])
        # reading order: band by y, then x
        boxes.sort(key=lambda b: (b[1] // max(1, (b[3] - b[1])), b[0]))
        return [Region(bbox=b, source="detector") for b in boxes]
