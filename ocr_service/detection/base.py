"""Backend contract: every accelerator delivers a normalized probability map."""
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from PIL import Image

from ocr_service.detection.postprocess import prob_map_to_regions

logger = logging.getLogger(__name__)


@dataclass
class Region:
    bbox: List[int]  # [x1, y1, x2, y2] in original image coordinates
    source: str = "detector"  # "detector" | "fullpage"


def full_page(image: Image.Image) -> List[Region]:
    w, h = image.size
    return [Region(bbox=[0, 0, w, h], source="fullpage")]


class BaseDetector(ABC):
    """Contract for detection backends.

    A backend:
    1. reports availability via real hardware/runtime probing (`available()`),
    2. loads its model lazily (`load()`),
    3. returns a normalized probability map from `infer()`: float32, shape
       (H, W) or (H, W, 1), values in [0, 1].

    Region extraction (thresholding, contours, reading order) is shared and
    lives in postprocess.py - backends never implement it themselves.
    """

    name = "base"

    def __init__(self, config=None, model_path: Optional[str] = None):
        self.cfg = config
        self.model_path = model_path

    # -- contract ---------------------------------------------------------
    @abstractmethod
    def available(self) -> bool:
        """True if this backend's hardware/runtime is usable right now."""

    @abstractmethod
    def infer(self, image: Image.Image) -> Optional[np.ndarray]:
        """Run detection, return the normalized probability map (or None)."""

    def load(self) -> None:
        """Optional heavy init (model load, device open). Safe to call twice."""

    # -- shared pipeline ----------------------------------------------------
    def is_available(self) -> bool:
        """Backward-compatible alias for available()."""
        return self.available()

    def detect(self, image: Image.Image, threshold: float = 0.35) -> List[Region]:
        """Return text regions in reading order; falls back to a full page."""
        if not self.available():
            return full_page(image)
        try:
            prob = self.infer(image)
        except Exception as exc:  # backend must never break OCR
            logger.warning("backend %s inference failed (%s), full-page fallback",
                           self.name, exc)
            return full_page(image)
        if prob is None:
            return full_page(image)
        w, h = image.size
        regions = prob_map_to_regions(prob, w, h, threshold)
        return regions or full_page(image)
