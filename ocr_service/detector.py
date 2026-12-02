"""Backward-compatible shim.

The detector framework moved to ocr_service.detection (issue #25).
This module keeps old imports working: ocr_service.detector.TextDetector /
Region / full_page behave exactly as before.
"""
from ocr_service.detection import Region, create_detector, probe_backends  # noqa: F401
from ocr_service.detection.base import BaseDetector, full_page  # noqa: F401
from ocr_service.detection.edgetpu import EdgeTpuDetector as TextDetector  # noqa: F401

__all__ = ["Region", "TextDetector", "BaseDetector", "full_page",
           "create_detector", "probe_backends"]
