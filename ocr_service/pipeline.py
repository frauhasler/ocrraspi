"""OCR pipeline: PDF/image -> detection (accelerator backend) -> recognition."""
import logging
import time
from typing import Dict, List, Optional

from ocr_service.detection import BaseDetector, create_detector
from ocr_service.preprocess import Preprocessor
from ocr_service.recognizer import recognize_region

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
PDF_EXT = {".pdf"}


class OcrPipeline:
    def __init__(self, config, detector: Optional[BaseDetector] = None):
        self.cfg = config
        self.detector = detector or create_detector(config)
        self.preprocessor = Preprocessor(config)

    def engine(self) -> str:
        return f"{self.detector.name}+tesseract" if self.detector.available() \
            else "tesseract"

    def run(self, filename: str, data: bytes) -> Dict:
        """Process an uploaded file. Returns dict with pages, meta."""
        t0 = time.perf_counter()
        ext = _ext(filename)
        if ext in PDF_EXT:
            from ocr_service.pdf_ingest import render_pages
            pages_iter = render_pages(data, scale=self.cfg.pdf_scale)
        elif ext in SUPPORTED_IMAGE_EXT:
            import io
            from PIL import Image
            img = Image.open(io.BytesIO(data))
            pages_iter = [(1, img)]
        else:
            raise ValueError(f"Unsupported file type: {ext or 'unknown'}")

        pages: List[Dict] = []
        for page_no, image in pages_iter:
            if self.preprocessor.enabled:
                image = self.preprocessor.process(image)
            pages.append(self._ocr_page(page_no, image))
        pages.sort(key=lambda p: p["page"])
        return {
            "pages": pages,
            "meta": {
                "source": filename,
                "engine": self.engine(),
                "languages": self.cfg.languages,
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
            },
        }

    def _ocr_page(self, page_no: int, image) -> Dict:
        regions = self.detector.detect(image)
        results = []
        for reg in regions:
            rec = recognize_region(image, reg.bbox, languages=self.cfg.languages)
            if not rec["text"]:
                continue
            results.append({
                "bbox": reg.bbox,
                "text": rec["text"],
                "confidence": rec["confidence"],
            })
        text = "\n".join(r["text"] for r in results)
        return {"page": page_no, "text": text, "regions": results}


def _ext(name: str) -> str:
    from pathlib import Path
    return Path(name).suffix.lower()
