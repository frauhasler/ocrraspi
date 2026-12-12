"""Optional image preprocessing before detection/recognition (issue #21).

Stages (in order), all fail-safe - any problem just returns the input image:
1. auto-rotate: Tesseract OSD orientation detection; rotated only when the
   orientation confidence is high enough
2. deskew: OpenCV text-mask angle estimation + PIL rotation, capped at +/-15 deg
3. optional: denoise (fastNlMeansDenoisingColored) + CLAHE contrast enhancement

Enabled via config `preprocess: true`; stage 3 additionally needs
`preprocess_denoise: true`. Applied operations and latency are logged.
"""
import logging
import time
from typing import List

from PIL import Image

logger = logging.getLogger(__name__)


class Preprocessor:
    def __init__(self, config):
        self.enabled = bool(getattr(config, "preprocess", False))
        self.denoise = bool(getattr(config, "preprocess_denoise", False))
        # Tesseract reports an orientation confidence; below this we keep the
        # image as-is (a wrong rotation is worse than none).
        self.osd_min_confidence = 5.0

    def process(self, image: Image.Image) -> Image.Image:
        if not self.enabled:
            return image
        ops: List[str] = []
        t0 = time.perf_counter()
        image = self._auto_rotate(image, ops)
        image = self._deskew(image, ops)
        if self.denoise:
            image = self._enhance(image, ops)
        if ops:
            logger.info("preprocess: %s (%.0f ms)", ", ".join(ops),
                        (time.perf_counter() - t0) * 1000)
        return image

    # -- 1. auto-rotate via Tesseract OSD ------------------------------------
    def _auto_rotate(self, image: Image.Image, ops: List[str]) -> Image.Image:
        try:
            import pytesseract
            osd = pytesseract.image_to_osd(image)
        except Exception as exc:  # tesseract missing, OSD failed, no text: skip
            logger.debug("OSD unavailable (%s), skipping auto-rotate", exc)
            return image
        rotate_by = None
        confidence = 0.0
        for line in osd.splitlines():
            if line.startswith("Rotate:"):
                try:
                    rotate_by = int(float(line.split(":", 1)[1].strip()))
                except ValueError:
                    return image
            elif line.startswith("Orientation confidence:"):
                try:
                    confidence = float(line.split(":", 1)[1].strip())
                except ValueError:
                    confidence = 0.0
        if rotate_by not in (90, 180, 270):
            return image
        if confidence < self.osd_min_confidence:
            logger.debug("OSD confidence %.1f too low, keeping orientation",
                         confidence)
            return image
        # "Rotate: 90" == rotate clockwise by 90 deg == PIL rotate(-90)
        image = image.rotate(-rotate_by, expand=True)
        ops.append(f"auto-rotate {rotate_by}deg")
        return image

    # -- 2. deskew via OpenCV text-mask angle -----------------------------------
    def _deskew(self, image: Image.Image, ops: List[str]) -> Image.Image:
        import cv2
        import numpy as np
        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        # text mask: dark pixels (THRESH_OTSU picks the text/ground split)
        mask = cv2.threshold(gray, 0, 255,
                             cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        coords = cv2.findNonZero(mask)
        if coords is None or len(coords) < 50:
            return image  # not enough structure to estimate an angle
        # OpenCV 5.x: minAreaRect routes through convexHull, which only
        # accepts CV_32F/CV_32S points; findNonZero may return another dtype.
        points = coords.reshape(-1, 2).astype(np.float32)
        angle = cv2.minAreaRect(points)[-1]
        if angle < -45:
            angle += 90  # cv2 angle convention: fold into [-45, 45)
        if abs(angle) < 0.5:
            return image  # already straight
        if abs(angle) > 15:
            # more than a skew - probably rotation or a pattern we should
            # not touch (OSD already handled real rotations)
            return image
        image = image.rotate(angle, expand=True,
                             resample=Image.BICUBIC)
        ops.append(f"deskew {-angle:.1f}deg")
        return image

    # -- 3. denoise + CLAHE (optional) -------------------------------------------
    def _enhance(self, image: Image.Image, ops: List[str]) -> Image.Image:
        import cv2
        import numpy as np
        arr = np.asarray(image.convert("RGB"))
        arr = cv2.fastNlMeansDenoisingColored(arr, None, 5, 5, 7, 21)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_channel, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab = cv2.merge((clahe.apply(l_channel), a, b))
        arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        ops.append("denoise+clahe")
        return Image.fromarray(arr)
