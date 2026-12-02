"""Detector backend framework.

Accelerator-agnostic text detection: every backend (Edge TPU, XDNA2, Vulkan,
CPU fallback) implements the same contract and is discovered at runtime via
real hardware access - never via architecture checks. The package therefore
runs unmodified on AMD64 and aarch64 alike (issue #25).
"""
from ocr_service.detection.base import BaseDetector, Region, full_page
from ocr_service.detection.registry import BACKENDS, PRIORITY, create_detector, probe_backends

__all__ = [
    "BaseDetector", "Region", "full_page",
    "create_detector", "probe_backends", "BACKENDS", "PRIORITY",
]
