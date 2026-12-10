"""Typed errors with a consistent JSON error shape (issue #23).

Every error response looks like:
    {"error": {"code": "...", "message": "..."}, "request_id": "..."}
No internal tracebacks leak to clients.
"""
from typing import Optional


class OcrError(Exception):
    """Base class for typed service errors."""

    code = "internal_error"
    status = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message

    def body(self, request_id: Optional[str]) -> dict:
        return {
            "error": {"code": self.code, "message": self.message},
            "request_id": request_id,
        }


class UnsupportedFileError(OcrError):
    code = "unsupported_file"
    status = 400


class TooLargeError(OcrError):
    code = "file_too_large"
    status = 413


class UnauthorizedError(OcrError):
    code = "unauthorized"
    status = 401


class OcrFailedError(OcrError):
    code = "ocr_failed"
    status = 500
