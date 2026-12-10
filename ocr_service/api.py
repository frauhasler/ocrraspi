"""FastAPI application for ocrraspi."""
import logging
from typing import Optional

import anyio
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from ocr_service import output as out
from ocr_service.config import Config, load_config, setup_logging
from ocr_service.jobs import DONE, JobStore
from ocr_service.pipeline import OcrPipeline, PDF_EXT, SUPPORTED_IMAGE_EXT
from ocr_service.recognizer import tesseract_available

logger = logging.getLogger("ocrraspi")


def create_app(cfg: Optional[Config] = None) -> FastAPI:
    cfg = cfg or load_config()
    setup_logging(cfg)
    app = FastAPI(title="ocrraspi", version="0.3.0",
                  description="OCR service for Raspberry Pi and friends "
                              "(Edge TPU / XDNA2 / Vulkan detection backends)")
    pipeline = OcrPipeline(cfg)

    # OCR (PDF render, accelerator inference, Tesseract) is blocking work and
    # must never run on the event loop: all pipeline work is offloaded to
    # worker threads, bounded by max_workers (issue #20). /health therefore
    # keeps responding while OCR jobs are running.
    limiter = anyio.CapacityLimiter(cfg.max_workers)
    jobs = JobStore()

    def _validate(filename: Optional[str], data: bytes) -> None:
        ext = "." + (filename or "").rsplit(".", 1)[-1].lower()
        if "." not in (filename or "") or (
            ext not in SUPPORTED_IMAGE_EXT and ext not in PDF_EXT
        ):
            raise HTTPException(
                400, f"Unsupported file type. Supported: "
                     f"{sorted(SUPPORTED_IMAGE_EXT | PDF_EXT)}")
        if len(data) > cfg.max_upload_bytes:
            raise HTTPException(400, f"File too large (max {cfg.max_upload_mb} MB)")
        if not tesseract_available():
            raise HTTPException(500, "tesseract binary not available on host")

    def _format(result: dict, output_mode: str, save: bool, filename: str):
        """Build the sync response (and optionally save) from a pipeline result."""
        if output_mode == "json":
            body = out.format_json(result["pages"], result["meta"])
            if save:
                out.save_result(out.result_to_string(body, "json"),
                                cfg.output_dir, filename, "json")
            return JSONResponse(body)
        pages_text = out.format_text(result["pages"])
        if save:
            out.save_result(pages_text, cfg.output_dir, filename, "text")
        return PlainTextResponse(pages_text)

    def _execute_job(job_id: str, filename: str, data: bytes) -> None:
        """Runs in a worker thread (never on the event loop)."""
        jobs.set_running(job_id)
        try:
            result = pipeline.run(filename, data)
            jobs.finish(job_id, result)
        except ValueError as exc:
            jobs.fail(job_id, str(exc))
        except Exception as exc:  # pragma: no cover
            logger.exception("job %s failed", job_id)
            jobs.fail(job_id, f"OCR failed: {exc}")

    async def _run_job(job_id: str, filename: str, data: bytes) -> None:
        async with limiter:
            await anyio.to_thread.run_sync(_execute_job, job_id, filename, data)

    @app.post("/ocr")
    async def ocr(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        output_mode: str = Query(cfg.output_mode, pattern="^(text|json)$"),
        save: bool = Query(False),
        async_mode: bool = Query(False, alias="async"),
    ):
        data = await file.read()
        _validate(file.filename, data)

        if async_mode:
            job = jobs.create(file.filename, output_mode, save)
            background_tasks.add_task(_run_job, job.id, file.filename, data)
            return JSONResponse(
                {"job_id": job.id, "status": job.status,
                 "status_url": f"/jobs/{job.id}"},
                status_code=202)

        async with limiter:
            try:
                result = await anyio.to_thread.run_sync(
                    pipeline.run, file.filename, data)
            except ValueError as exc:
                raise HTTPException(400, str(exc))
            except Exception as exc:  # pragma: no cover
                logger.exception("OCR failed")
                raise HTTPException(500, f"OCR failed: {exc}")
        return _format(result, output_mode, save, file.filename)

    @app.get("/jobs/{job_id}")
    async def get_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job id: {job_id}")
        body = {
            "job_id": job.id,
            "status": job.status,
            "filename": job.filename,
            "created_at": job.created_at,
            "finished_at": job.finished_at,
            "error": job.error,
        }
        if job.status == DONE and job.result is not None:
            if job.output_mode == "json":
                body["result"] = out.format_json(job.result["pages"],
                                                 job.result["meta"])
            else:
                body["result"] = out.format_text(job.result["pages"])
        return body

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
