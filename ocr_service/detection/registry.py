"""Backend registry: selection and runtime availability probing.

Selection is config-driven (`accelerator: auto|edgetpu|xdna2|vulkan|cpu`).
"auto" walks the priority order and picks the first backend whose hardware
probe succeeds. Probing happens via real runtime/hardware access - there are
deliberately NO architecture checks anywhere.
"""
import logging
from typing import List, Optional

from ocr_service.detection.base import BaseDetector
from ocr_service.detection.cpu import CpuFallbackDetector
from ocr_service.detection.edgetpu import EdgeTpuDetector
from ocr_service.detection.vulkan import VulkanDetector
from ocr_service.detection.xdna2 import Xdna2Detector

logger = logging.getLogger(__name__)

BACKENDS = {
    "edgetpu": EdgeTpuDetector,
    "xdna2": Xdna2Detector,
    "vulkan": VulkanDetector,
    "cpu": CpuFallbackDetector,
}

PRIORITY = ["edgetpu", "xdna2", "vulkan", "cpu"]


def _instantiate(cfg, name: str) -> Optional[BaseDetector]:
    cls = BACKENDS.get(name)
    if cls is None:
        logger.warning("Unknown detector backend '%s' (known: %s)",
                       name, sorted(BACKENDS))
        return None
    try:
        det = cls(cfg)
        det.load()
        return det
    except Exception as exc:  # a broken backend must never break the service
        logger.warning("Backend '%s' failed to load: %s", name, exc)
        return None


def probe_backends(cfg) -> List[dict]:
    """Probe every known backend once; return [{name, available}]."""
    report = []
    for name in PRIORITY:
        det = _instantiate(cfg, name)
        report.append({"name": name,
                       "available": bool(det and det.available())})
    return report


def create_detector(cfg) -> BaseDetector:
    """Return the configured (or auto-detected) detector backend."""
    choice = str(getattr(cfg, "accelerator", "auto") or "auto").lower().strip()
    order = PRIORITY if choice in ("", "auto") else [choice]
    for name in order:
        if name not in BACKENDS:
            logger.warning("Unknown accelerator '%s', falling back to auto", choice)
            continue
        det = _instantiate(cfg, name)
        if det and det.available():
            logger.info("Active detector backend: %s", det.name)
            return det
        logger.info("Detector backend '%s' not available", name)
    logger.info("Active detector backend: cpu (fallback)")
    return CpuFallbackDetector(cfg)
