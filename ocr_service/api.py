"""FastAPI application for ocrraspi."""
import logging
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from ocr_service import output as out
from ocr_service.config import Config, load_config, setup_logging
from ocr_service.pipeline import OcrPipeline, PDF_EXT, SUPPORTED_IMAGE_EXT
from ocr_service.recognizer import tesseract_available

logger = logging.getLogger("ocrraspi")


def create_app(cfg: Optional[Config] = None) -> FastAPI:
    cfg = cfg or load_config()
    setup_logging(cfg)
    app = FastAPI(title="ocrraspi", version="0.2.0",
                  description="OCR service for Raspberry Pi and friends "
                              "(Edge TPU / XDNA2 / Vulkan detection backends)")
    pipeline = OcrPipeline(cfg)

    @app.post("/ocr")
    async def ocr(
        file: UploadFile = File(...),
        output_mode: str = Query(cfg.output_mode, pattern="^(text|json)$"),
        save: bool = Query(False),
    ):
        data = await file.read()
        ext = "." + (file.filename or "").rsplit(".", 1)[-1].lower()
        if "." not in (file.filename or "") or (
            ext not in SUPPORTED_IMAGE_EXT and ext not in PDF_EXT
        ):
            raise HTTPException(400, f"Unsupported file type. Supported: "
                                     f"{sorted(SUPPORTED_IMAGE_EXT | PDF_EXT)}")
        if len(data) > cfg.max_upload_bytes:
            raise HTTPException(400, f"File too large (max {cfg.max_upload_mb} MB)")
        if not tesseract_available():
            raise HTTPException(500, "tesseract binary not available on host")

        try:
            result = pipeline.run(file.filename, data)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:  # pragma: no cover
            logger.exception("OCR failed")
            raise HTTPException(500, f"OCR failed: {exc}")

        if output_mode == "json":
            body = out.format_json(result["pages"], result["meta"])
            content = out.result_to_string(body, "json")
            if save:
                out.save_result(content, cfg.output_dir, file.filename, "json")
            return JSONResponse(body)
        pages_text = out.format_text(result["pages"])
        if save:
            out.save_result(pages_text, cfg.output_dir, file.filename, "text")
        return PlainTextResponse(pages_text)

    @app.get("/health")
    async def health():
        det = pipeline.detector
        return {
            "status": "ok",
            "engine": pipeline.engine(),
            "detector": {
                "name": det.name,
                "available": det.available(),
            },
            # legacy field kept for existing consumers
            "tpu_available": det.name == "edgetpu" and det.available(),
            "tesseract": tesseract_available(),
        }

    return app


cfg = load_config()
app = create_app(cfg)
