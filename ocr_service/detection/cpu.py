"""CPU fallback backend: no accelerator -> classic full-page Tesseract OCR."""
from typing import List, Optional

import numpy as np
from PIL import Image

from ocr_service.detection.base import BaseDetector, Region, full_page


class CpuFallbackDetector(BaseDetector):
    """Always available, always returns one full-page region."""

    name = "cpu"

    def available(self) -> bool:
        return True

    def infer(self, image: Image.Image) -> Optional[np.ndarray]:
        return None  # never called: detect() is overridden

    def detect(self, image: Image.Image, threshold: float = 0.35) -> List[Region]:
        return full_page(image)
