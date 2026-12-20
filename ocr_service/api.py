"""FastAPI application for ocrraspi."""
import logging
import time
import uuid
from typing import Optional

import anyio
from fastapi import BackgroundTasks, FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ocr_service import output as out
from ocr_service.config import Config, load_config, setup_logging
from ocr_service.errors import (OcrError, OcrFailedError, RateLimitedError,
                                 TooLargeError, UnsupportedFileError)
from ocr_service.jobs import DONE, JobStore
from ocr_service.metrics import Metrics
from ocr_service.pipeline import OcrPipeline, PDF_EXT, SUPPORTED_IMAGE_EXT
from ocr_service.rate_limit import RateLimiter
from ocr_service.recognizer import tesseract_available

logger = logging.getLogger("ocrraspi")


def create_app(cfg: Optional[Config] = None) -> FastAPI:
    cfg = cfg or load_config()
    setup_logging(cfg)
    app = FastAPI(title="ocrraspi", version="0.4.0",
                  description="OCR service for Raspberry Pi and friends "
                              "(Edge TPU / XDNA2 / Vulkan detection backends)")
    pipeline = OcrPipeline(cfg)

    # OCR (PDF render, accelerator inference, Tesseract) is blocking work and
    # must never run on the event loop: all pipeline work is offloaded to
    # worker threads, bounded by max_workers (issue #20).
    limiter = anyio.CapacityLimiter(cfg.max_workers)
    jobs = JobStore()
    metrics = Metrics()
    rate_limiter = RateLimiter(cfg.rate_limit_ocr_per_minute,
                               cfg.rate_limit_ocr_per_hour) \
        if cfg.rate_limit_enabled else None
    metrics.set_detector_available(1 if pipeline.detector.available() else 0)

    def _request_id(request: Request) -> str:
        return getattr(request.state, "request_id", None) or ""

    # -- middleware: request id, logging, early size reject, metrics ----------
    @app.middleware("http")
    async def observability(request: Request, call_next):
        request.state.request_id = (
            request.headers.get("X-Request-ID") or uuid.uuid4().hex)
        if (rate_limiter is not None and request.method == "POST"
                and request.url.path == "/ocr"):
            client_ip = request.client.host if request.client else "unknown"
            retry_after = rate_limiter.check(client_ip)
            if retry_after is not None:
                exc = RateLimitedError("OCR rate limit exceeded")
                metrics.inc_request(request.method, exc.status)
                metrics.inc_rate_limited(client_ip)
                logger.info("rate limit exceeded: client=%s retry_after=%d [req %s]",
                            client_ip, retry_after, request.state.request_id)
                return JSONResponse(
                    exc.body(request.state.request_id), status_code=exc.status,
                    headers={"Retry-After": str(retry_after),
                             "X-Request-ID": request.state.request_id})
        # reject oversized uploads before reading the body (issue #23)
        content_length = request.headers.get("content-length")
        if (request.url.path == "/ocr" and content_length
                and int(content_length) > cfg.max_upload_bytes):
            exc = TooLargeError(f"File too large (max {cfg.max_upload_mb} MB)")
            logger.info("rejected oversized upload: %s", request.state.request_id)
            metrics.inc_request(request.method, exc.status)
            return JSONResponse(exc.body(request.state.request_id),
                                status_code=exc.status)
        t0 = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - t0) * 1000
        response.headers["X-Request-ID"] = request.state.request_id
        metrics.inc_request(request.method, response.status_code)
        metrics.observe_latency(duration_ms)
        logger.info("%s %s -> %s (%.0f ms) [req %s]",
                    request.method, request.url.path, response.status_code,
                    duration_ms, request.state.request_id)
        return response

    # -- consistent error shape (issue #23) -------------------------------------
    @app.exception_handler(OcrError)
    async def _ocr_error_handler(request: Request, exc: OcrError):
        return JSONResponse(exc.body(_request_id(request)), status_code=exc.status)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error_handler(request: Request, exc: StarletteHTTPException):
        return JSONResponse(
            {"error": {"code": f"http_{exc.status_code}",
                       "message": str(exc.detail)},
             "request_id": _request_id(request)},
            status_code=exc.status_code, headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            {"error": {"code": "invalid_request",
                       "message": "invalid request parameters"},
             "request_id": _request_id(request)},
            status_code=422)

    def _validate(filename: Optional[str], data: bytes) -> None:
        ext = "." + (filename or "").rsplit(".", 1)[-1].lower()
        if "." not in (filename or "") or (
            ext not in SUPPORTED_IMAGE_EXT and ext not in PDF_EXT
        ):
            raise UnsupportedFileError(
                f"Unsupported file type. Supported: "
                f"{sorted(SUPPORTED_IMAGE_EXT | PDF_EXT)}")
        if len(data) > cfg.max_upload_bytes:
            raise TooLargeError(f"File too large (max {cfg.max_upload_mb} MB)")
        if not tesseract_available():
            raise OcrFailedError("tesseract binary not available on host")

    def _format(result: dict, output_mode: str, save: bool, filename: str):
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
        jobs.set_running(job_id)
        metrics.inc_job("running")
        try:
            result = pipeline.run(filename, data)
            jobs.finish(job_id, result)
            metrics.inc_job("done")
        except ValueError as exc:
            jobs.fail(job_id, str(exc))
            metrics.inc_job("error")
        except Exception as exc:  # pragma: no cover
            logger.exception("job %s failed", job_id)
            jobs.fail(job_id, f"OCR failed: {exc}")
            metrics.inc_job("error")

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
            metrics.inc_job("queued")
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
                raise UnsupportedFileError(str(exc))
            except OcrError:
                raise
            except Exception as exc:  # pragma: no cover
                logger.exception("OCR failed")
                raise OcrFailedError(f"OCR failed: {exc}")
        return _format(result, output_mode, save, file.filename)

    @app.get("/jobs/{job_id}")
    async def get_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise StarletteHTTPException(404, f"unknown job id: {job_id}")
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

    @app.get("/metrics")
    async def metrics_endpoint():
        metrics.set_detector_available(1 if pipeline.detector.available() else 0)
        return PlainTextResponse(
            metrics.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8")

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
