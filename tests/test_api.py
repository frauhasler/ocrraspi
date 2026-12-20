from unittest.mock import patch
import io
import json
import logging
import time
import http.client
import threading

import pytest
from PIL import Image
from fastapi.testclient import TestClient

from ocr_service.api import create_app
from ocr_service.config import Config


def _client(cfg=None):
    cfg = cfg or Config()
    cfg.model_path = "models/does-not-exist.tflite"
    cfg.models = {"edgetpu": "models/does-not-exist.tflite"}
    app = create_app(cfg)
    return TestClient(app)


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (60, 20), "white").save(buf, format="PNG")
    return buf.getvalue()


FAKE = {
    "pages": [{"page": 1, "text": "OK", "regions": []}],
    "meta": {"source": "a.png", "engine": "tesseract",
             "languages": "deu+eng", "duration_ms": 1.0},
}


def test_health():
    with patch("ocr_service.api.tesseract_available", return_value=True):
        c = _client()
        r = c.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok" and "engine" in body


def test_ocr_rejects_bad_type():
    with patch("ocr_service.api.tesseract_available", return_value=True):
        c = _client()
        r = c.post("/ocr", files={"file": ("a.xyz", b"data", "application/octet-stream")})
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "unsupported_file"
        assert r.json()["request_id"]


def test_ocr_endpoint_mocked():
    with patch("ocr_service.api.tesseract_available", return_value=True), \
         patch("ocr_service.api.OcrPipeline.run", return_value=FAKE):
        c = _client()
        r = c.post("/ocr?output_mode=text", files={"file": ("a.png", _png(), "image/png")})
        assert r.status_code == 200
        assert "OK" in r.text


def test_rate_limit_disabled_by_default():
    with patch("ocr_service.api.tesseract_available", return_value=True), \
         patch("ocr_service.api.OcrPipeline.run", return_value=FAKE):
        c = _client()
        for _ in range(2):
            r = c.post("/ocr", files={"file": ("a.png", _png(), "image/png")})
            assert r.status_code == 200


def test_ocr_rate_limit_response_metrics_and_logging(caplog):
    cfg = Config(rate_limit_enabled=True, rate_limit_ocr_per_minute=1,
                 rate_limit_ocr_per_hour=10)
    with patch("ocr_service.api.tesseract_available", return_value=True), \
         patch("ocr_service.api.OcrPipeline.run", return_value=FAKE), \
         caplog.at_level(logging.INFO, logger="ocrraspi"):
        c = _client(cfg)
        first = c.post("/ocr", files={"file": ("a.png", _png(), "image/png")})
        assert first.status_code == 200
        second = c.post("/ocr", files={"file": ("a.png", _png(), "image/png")})
        assert second.status_code == 429
        body = second.json()
        assert body["error"]["code"] == "rate_limited"
        assert body["request_id"]
        assert second.headers["Retry-After"] == "60"
        assert second.headers["X-Request-ID"] == body["request_id"]
        assert c.get("/health").status_code == 200
        metrics = c.get("/metrics")
        assert 'ocr_rate_limited_total{client_ip="testclient"} 1' in metrics.text
        assert 'http_requests_total{method="POST",status="429"} 1' in metrics.text
        assert "testclient" in caplog.text
        assert body["request_id"] in caplog.text


def test_rate_limit_applies_to_async_jobs():
    cfg = Config(rate_limit_enabled=True, rate_limit_ocr_per_minute=1,
                 rate_limit_ocr_per_hour=10)
    with patch("ocr_service.api.tesseract_available", return_value=True), \
         patch("ocr_service.api.OcrPipeline.run", return_value=FAKE):
        c = _client(cfg)
        first = c.post("/ocr?async=true",
                       files={"file": ("a.png", _png(), "image/png")})
        assert first.status_code == 202
        second = c.post("/ocr?async=true",
                        files={"file": ("a.png", _png(), "image/png")})
        assert second.status_code == 429


def test_async_job_flow():
    with patch("ocr_service.api.tesseract_available", return_value=True), \
         patch("ocr_service.api.OcrPipeline.run", return_value=FAKE):
        c = _client()
        r = c.post("/ocr?async=true&output_mode=text",
                   files={"file": ("a.png", _png(), "image/png")})
        assert r.status_code == 202
        body = r.json()
        assert body["job_id"] and body["status_url"] == f"/jobs/{body['job_id']}"
        r2 = c.get(body["status_url"])
        assert r2.status_code == 200
        job = r2.json()
        assert job["status"] == "done"
        assert "OK" in job["result"]


def test_async_job_error_is_reported():
    def boom(self, filename, data):
        raise ValueError("Unsupported file type: .xyz")
    with patch("ocr_service.api.tesseract_available", return_value=True), \
         patch("ocr_service.api.OcrPipeline.run", boom):
        c = _client()
        r = c.post("/ocr?async=true", files={"file": ("a.xyz", b"data", "application/octet-stream")})
        # validation happens before job creation -> 400, no zombie job
        assert r.status_code == 400


def test_unknown_job_404():
    with patch("ocr_service.api.tesseract_available", return_value=True):
        c = _client()
        r = c.get("/jobs/nope")
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "http_404"


def test_request_id_generated_and_echoed():
    with patch("ocr_service.api.tesseract_available", return_value=True):
        c = _client()
        r1 = c.get("/health")
        assert r1.headers.get("X-Request-ID")
        rid = "my-custom-req-id"
        r2 = c.get("/health", headers={"X-Request-ID": rid})
        assert r2.headers["X-Request-ID"] == rid


def test_413_too_large():
    cfg = Config()
    cfg.max_upload_mb = 1
    cfg.model_path = "models/does-not-exist.tflite"
    cfg.models = {"edgetpu": "models/does-not-exist.tflite"}
    with patch("ocr_service.api.tesseract_available", return_value=True):
        c = _client(cfg)
        big = b"\x89PNG" + b"x" * (1024 * 1024 + 100)
        r = c.post("/ocr", files={"file": ("a.png", big, "image/png")})
        assert r.status_code == 413
        assert r.json()["error"]["code"] == "file_too_large"


def test_metrics_endpoint():
    with patch("ocr_service.api.tesseract_available", return_value=True):
        c = _client()
        c.get("/health")
        r = c.get("/metrics")
        assert r.status_code == 200
        assert "http_requests_total" in r.text
        assert "http_request_duration_ms" in r.text
        assert "text/plain" in r.headers["content-type"]


def test_job_failure_flow():
    def failing(self, filename, data):
        raise RuntimeError("tesseract exploded")
    with patch("ocr_service.api.tesseract_available", return_value=True), \
         patch("ocr_service.api.OcrPipeline.run", failing):
        c = _client()
        r = c.post("/ocr?async=true", files={"file": ("a.png", _png(), "image/png")})
        assert r.status_code == 202
        job = c.get(f"/jobs/{r.json()['job_id']}").json()
        assert job["status"] == "error"
        assert "tesseract exploded" in job["error"]


def _free_port() -> int:
    """Ask the OS for a currently unused port (bind port 0, read it, close)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def live_server(monkeypatch):
    """Real uvicorn server in a thread, with a deliberately slow pipeline.

    Integration test territory: real sockets, real server, timing assertions.
    Marked 'integration' so the default unit run skips it (CI runs it in the
    separate 'pytest -m integration' step).
    """
    import uvicorn
    from ocr_service.api import create_app as build

    def slow_run(self, filename, data):
        time.sleep(1.2)
        return FAKE

    monkeypatch.setattr("ocr_service.api.tesseract_available", lambda: True)
    monkeypatch.setattr("ocr_service.pipeline.OcrPipeline.run", slow_run)

    cfg = Config()
    cfg.model_path = "models/does-not-exist.tflite"
    cfg.models = {"edgetpu": "models/does-not-exist.tflite"}
    port_holder = {"port": _free_port()}
    server = uvicorn.Server(uvicorn.Config(build(cfg), host="127.0.0.1",
                                           port=port_holder["port"],
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    # wait for the server to accept connections
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port_holder["port"], timeout=1)
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                break
        except OSError:
            time.sleep(0.1)
    else:
        pytest.fail("test server did not start")
    yield port_holder["port"]
    server.should_exit = True
    thread.join(timeout=5)


def _post_async_job(port):
    boundary = "ocrtptest"
    body = (
        "--" + boundary + "\r\n"
        'Content-Disposition: form-data; name="file"; filename="a.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode() + _png() + (
        "\r\n--" + boundary + "--\r\n"
    ).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("POST", "/ocr?async=true", body=body,
                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    resp = conn.getresponse()
    return resp, resp.status


@pytest.mark.integration
def test_health_responds_while_ocr_running(live_server):
    """Issue #20 acceptance: /health answers while an OCR job is running."""
    port = live_server
    resp, status = _post_async_job(port)
    assert status == 202
    job_id = json.loads(resp.read())["job_id"]

    # the 1.2s OCR job is still running in a worker thread here:
    t0 = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/health")
    health_resp = conn.getresponse()
    health_ms = (time.time() - t0) * 1000
    assert health_resp.status == 200
    assert health_ms < 1000, f"/health took {health_ms:.0f} ms - event loop blocked?"

    # job finishes in the background
    deadline = time.time() + 15
    status_body = None
    while time.time() < deadline:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", f"/jobs/{job_id}")
        status_body = json.loads(conn.getresponse().read())
        if status_body["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert status_body["status"] == "done"
    assert "OK" in status_body["result"]
