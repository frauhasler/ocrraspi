"""Tesseract OCR recognition (default: German + English)."""
import logging
from typing import Dict, List

from PIL import Image

logger = logging.getLogger(__name__)

def tesseract_available() -> bool:
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False

def recognize_region(image: Image.Image, bbox: List[int],
                     languages: str = "deu+eng",
                     padding: int = 4) -> Dict:
    """Recognize one cropped region. Returns {text, confidence}."""
    import pytesseract
    x1, y1, x2, y2 = bbox
    w, h = image.size
    x1 = max(0, x1 - padding); y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding); y2 = min(h, y2 + padding)
    crop = image.crop((x1, y1, x2, y2))
    data = _run_tesseract(crop, languages, psm=7)
    if not _valid(data):
        # retry once with block mode for multi-line regions
        data = _run_tesseract(crop, languages, psm=6)
    words = [w for w in data.get("text", []) if w and str(w).strip()]
    confs = [c for c, t in zip(data.get("conf", []), data.get("text", []))
             if t and str(t).strip()]
    text = " ".join(str(t).strip() for t in words if str(t).strip())
    confidence = float(sum(confs) / len(confs)) if confs else 0.0
    return {"text": text, "confidence": round(confidence, 2)}

def _run_tesseract(img: Image.Image, languages: str, psm: int) -> Dict:
    import pytesseract
    return pytesseract.image_to_data(
        img, lang=languages, config=f"--oem 1 --psm {psm}",
        output_type=pytesseract.Output.DICT)

def _valid(data: Dict) -> bool:
    return any(t and str(t).strip() for t in data.get("text", []))
