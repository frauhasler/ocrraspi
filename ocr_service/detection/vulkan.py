"""Vulkan GPU backend (ncnn) - placeholder, see issue #28.

Availability probing is wired into the registry; the implementation (ncnn
with the Vulkan backend, cross-platform on AMD64 and aarch64) lands with
issue #28. The probe never raises.
"""
import logging
from typing import Optional

import numpy as np
from PIL import Image

from ocr_service.detection.base import BaseDetector

logger = logging.getLogger(__name__)


class VulkanDetector(BaseDetector):
    name = "vulkan"

    def available(self) -> bool:
        try:
            import ncnn  # noqa: F401  (implementation: issue #28)
        except ImportError:
            return False
        return False  # not implemented yet (issue #28)

    def infer(self, image: Image.Image) -> Optional[np.ndarray]:
        raise NotImplementedError("Vulkan backend is implemented in issue #28")
