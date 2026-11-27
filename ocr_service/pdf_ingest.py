"""Render PDF pages to PIL images, page by page (memory safe)."""
import logging
from typing import Iterator, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

def pdf_page_count(data: bytes) -> int:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(data)
    try:
        return len(pdf)
    finally:
        pdf.close()

def render_pages(data: bytes, scale: float = 2.5) -> Iterator[Tuple[int, Image.Image]]:
    """Yield (page_number starting at 1, PIL.Image) one page at a time."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(data)
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            try:
                bitmap = page.render(scale=scale)
                pil = bitmap.to_pil()
                yield i + 1, pil
            finally:
                page.close()
    finally:
        pdf.close()
