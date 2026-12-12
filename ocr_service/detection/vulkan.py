"""Vulkan GPU backend: ncnn with the Vulkan compute path (issue #28).

Works on any GPU with a Vulkan driver - AMD64 and aarch64 alike, including
Pi 4/5 (V3D Mesa driver) and discrete GPUs. Availability is probed via the
runtime (`ncnn.get_gpu_count() > 0`); if Vulkan init fails at load time
(driver present but device unsuitable) the backend just reports unavailable
and the registry picks the next backend. No architecture checks anywhere.

Model: DBNet-style detector converted to ncnn format (`.param` + `.bin`),
see models/README.md and scripts/get_model.sh.
"""
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from ocr_service.detection.base import BaseDetector

logger = logging.getLogger(__name__)


class VulkanDetector(BaseDetector):
    """Text detection on a Vulkan GPU with a DBNet ncnn model."""

    name = "vulkan"

    # DBNet/PaddleOCR ImageNet-style normalization (same as the XDNA2 backend)
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    # ncnn blob names depend on the conversion; DBNet exports use these.
    INPUT_BLOB = "input"
    OUTPUT_BLOB = "prob"

    def __init__(self, config=None, model_path: Optional[str] = None,
                 input_size: int = 0):
        resolved = model_path
        if resolved is None and config is not None:
            models = getattr(config, "models", None) or {}
            resolved = models.get("vulkan")
        super().__init__(config, resolved)
        self.input_size = input_size or getattr(config, "detector_input_size", 736)
        self._net = None
        self._input_hw = (self.input_size, self.input_size)
        if config is not None:
            self.load()  # eager probe at startup, like the other backends

    # -- BaseDetector contract ---------------------------------------------
    def available(self) -> bool:
        return self._net is not None

    def load(self) -> None:
        if self._net is not None:
            return
        param = self.model_path
        if not param or not Path(param).exists():
            logger.warning("ncnn model %s not found, backend disabled", param)
            return
        blob = str(param)[:-len(".param")] + ".bin" if param.endswith(".param") \
            else str(param) + ".bin"
        if not Path(blob).exists():
            logger.warning("ncnn weights %s not found, backend disabled", blob)
            return
        try:
            import ncnn
        except ImportError:
            logger.warning("ncnn (pyncnn) not installed, Vulkan backend disabled")
            return
        try:
            if int(ncnn.get_gpu_count()) <= 0:
                logger.warning("no Vulkan-capable GPU (get_gpu_count == 0), "
                               "Vulkan backend disabled")
                return
            opt = ncnn.Option()
            # compute on the GPU; fall back is handled by the registry
            opt.use_vulkan_compute = True
            net = ncnn.Net()
            net.opt = opt
            net.load_param(str(param))
            net.load_bin(blob)
        except Exception as exc:
            # driver present but device/driver unsuitable -> stay disabled
            logger.warning("Vulkan init failed (%s), backend disabled", exc)
            return
        self._net = net
        logger.info("Vulkan detector loaded: %s (+ %s), input %s",
                    param, blob, self._input_hw)

    def infer(self, image: Image.Image) -> Optional[np.ndarray]:
        if self._net is None:
            return None
        import ncnn
        t0 = time.perf_counter()
        arr = self._preprocess(image)
        mat = self._numpy_to_mat(ncnn, arr)
        ex = self._net.extract(mat)
        ex.input(self.INPUT_BLOB, mat)
        ret, out = ex.extract(self.OUTPUT_BLOB)
        if ret != 0 or out is None:
            return None
        logger.debug("GPU inference took %.1f ms",
                     (time.perf_counter() - t0) * 1000)
        return self._postprocess_output(self._mat_to_array(out))

    # -- helpers ------------------------------------------------------------
    def _preprocess(self, image: Image.Image) -> np.ndarray:
        h, w = self._input_hw
        img = image.convert("RGB").resize((w, h), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - self.MEAN) / self.STD
        return arr  # HWC, as ncnn expects for Mat conversion

    @staticmethod
    def _numpy_to_mat(ncnn, arr: np.ndarray):
        """HWC numpy -> ncnn.Mat, across pyncnn binding versions."""
        factory = getattr(ncnn.Mat, "from_numpy", None)
        return factory(arr) if callable(factory) else ncnn.Mat(arr)

    @staticmethod
    def _mat_to_array(mat) -> np.ndarray:
        """ncnn.Mat -> numpy, across pyncnn binding versions."""
        for attr in ("as_array", "to_numpy", "numpy"):
            fn = getattr(mat, attr, None)
            if callable(fn):
                return np.asarray(fn())
        return np.asarray(mat)  # __array__ protocol or plain ndarray

    @staticmethod
    def _postprocess_output(raw: np.ndarray) -> np.ndarray:
        """Squeeze to (H, W); sigmoid for raw logits; clip to [0, 1]."""
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3:  # ncnn convention: HWC, take the prob channel
            arr = arr[..., 0] if arr.shape[-1] == 1 else arr[0]
        while arr.ndim > 2:
            arr = arr[0]
        if arr.ndim != 2:
            arr = arr[..., 0]
        if arr.min() < 0.0 or arr.max() > 1.0:  # raw logits, not a prob map
            arr = 1.0 / (1.0 + np.exp(-arr))
        return np.clip(arr, 0.0, 1.0)
