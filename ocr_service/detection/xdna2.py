"""AMD XDNA2 (Ryzen AI NPU) backend - placeholder, see issue #27.

Availability probing is already wired into the registry; the implementation
(ONNX Runtime + VitisAI execution provider) lands with issue #27. The probe
never raises: on machines without the NPU stack the backend simply reports
unavailable and the registry moves on.
"""
import logging
from typing import Optional

import numpy as np
from PIL import Image

from ocr_service.detection.base import BaseDetector

logger = logging.getLogger(__name__)


class Xdna2Detector(BaseDetector):
    name = "xdna2"

    def available(self) -> bool:
        try:
            import onnxruntime  # noqa: F401  (implementation: issue #27)
        except ImportError:
            return False
        return False  # not implemented yet (issue #27)

    def infer(self, image: Image.Image) -> Optional[np.ndarray]:
        raise NotImplementedError("XDNA2 backend is implemented in issue #27")
