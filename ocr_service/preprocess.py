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
import math
import time
from typing import List

from PIL import Image

logger = logging.getLogger(__name__)


def _mask_angle(points):
    """Skew angle (deg, CCW-positive) of a point cloud via PCA.

    Conventions:
    - image coords are x right, y down, so a bar tilted up to the right
      (visually counter-clockwise) has a negative-slope principal axis and
      yields a POSITIVE angle here.
    - independent of the cv2.minAreaRect angle convention, which changed
      between OpenCV 4.4 ([-90, 0)) and 4.5+ ((0, 90]).
    """
    import numpy as np
    d = points - points.mean(axis=0)
    cov = d.T @ d
    evals, evecs = np.linalg.eigh(cov)
    v = evecs[:, int(np.argmax(evals))]
    if v[0] < 0:
        v = -v
    return math.degrees(math.atan2(-v[1], v[0]))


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
        points = coords.reshape(-1, 2).astype(np.float64)
        angle = _mask_angle(points)
        if abs(angle) < 0.5:
            return image  # already straight
        if abs(angle) > 15:
            # more than a skew - probably rotation or a pattern we should
            # not touch (OSD already handled real rotations)
            return image
        # angle is CCW-positive; correcting the tilt needs the opposite rotation
        image = image.rotate(-angle, expand=True, resample=Image.BICUBIC,
                             fillcolor=(255,) * len(image.getbands()))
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
