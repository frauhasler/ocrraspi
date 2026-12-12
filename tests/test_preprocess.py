"""Preprocessor tests (issue #21)."""
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from ocr_service.config import Config
from ocr_service.preprocess import Preprocessor, _mask_angle


def _img(w=400, h=200):
    return Image.new("RGB", (w, h), "white")


def _pre(cfg_updates=None):
    cfg = Config()
    cfg.preprocess = True
    if cfg_updates:
        for k, v in cfg_updates.items():
            setattr(cfg, k, v)
    return Preprocessor(cfg)


def test_disabled_by_default_returns_same_image():
    p = Preprocessor(Config())
    img = _img()
    assert p.process(img) is img


def test_enabled_and_noop():
    p = _pre({"preprocess_denoise": False})
    img = _img()
    with patch("pytesseract.image_to_osd",
               return_value="Rotate: 0\nOrientation confidence: 99.0"):
        out = p.process(img)
    assert out.size == img.size  # nothing to do


def test_auto_rotate_90():
    p = _pre()
    with patch("pytesseract.image_to_osd",
               return_value="Rotate: 90\nOrientation confidence: 12.0"):
        out = p.process(_img(400, 200))
    # 90 deg rotation swaps dimensions (expand=True)
    assert out.size == (200, 400)


def test_auto_rotate_low_confidence_kept():
    p = _pre()
    with patch("pytesseract.image_to_osd",
               return_value="Rotate: 180\nOrientation confidence: 1.0"):
        out = p.process(_img(400, 200))
    assert out.size == (400, 200)


def test_osd_failure_returns_input():
    p = _pre()
    with patch("pytesseract.image_to_osd",
               side_effect=RuntimeError("no OSD")):
        out = p.process(_img())
    assert out.size == (400, 200)


def _skewed_text_image(angle_deg=7):
    """White image with a long black bar rotated by angle_deg (text stand-in)."""
    import cv2
    canvas = np.full((300, 800), 255, dtype=np.uint8)
    bar = np.full((20, 700), 255, dtype=np.uint8)  # white-on-white is invisible
    M = cv2.getRotationMatrix2D((350, 10), angle_deg, 1.0)
    bar = cv2.warpAffine(bar, M, (700, 20))
    x0, y0 = 50, 140
    canvas[y0:y0 + 20, x0:x0 + 700] = np.minimum(
        canvas[y0:y0 + 20, x0:x0 + 700], 255 - bar)  # bar=255 -> black
    return Image.fromarray(canvas)


def _measured_angle(img):
    """CCW-positive tilt (deg) of the dark structure, via the same PCA helper."""
    import cv2
    gray = np.asarray(img.convert("L"))
    mask = cv2.threshold(gray, 0, 255,
                         cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = cv2.findNonZero(mask)
    assert coords is not None, "test image has no dark structure"
    return _mask_angle(coords.reshape(-1, 2).astype(np.float64))


def test_deskew_corrects_skew():
    p = _pre()
    with patch("pytesseract.image_to_osd",
               return_value="Rotate: 0\nOrientation confidence: 99.0"):
        skewed = _skewed_text_image(7)
        out = p.process(skewed)
    assert abs(_measured_angle(out)) < 1.5


def test_deskew_caps_at_15_degrees():
    p = _pre()
    with patch("pytesseract.image_to_osd",
               return_value="Rotate: 0\nOrientation confidence: 99.0"):
        extreme = _skewed_text_image(35)
        out = p.process(extreme)
    # 35 deg is beyond the cap -> image untouched by deskew
    assert abs(_measured_angle(out)) > 20


def test_enhance_returns_same_size_and_pil():
    p = _pre({"preprocess_denoise": True})
    out = p._enhance(_img(120, 60), [])
    assert isinstance(out, Image.Image)
    assert out.size == (120, 60)
