from unittest.mock import patch
import io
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


def test_api_key_enforced():
    cfg = Config()
    cfg.api_key = "s3cret"
    cfg.model_path = "models/does-not-exist.tflite"
    cfg.models = {"edgetpu": "models/does-not-exist.tflite"}
    with patch("ocr_service.api.tesseract_available", return_value=True), \
         patch("ocr_service.api.OcrPipeline.run", return_value=FAKE):
        c = _client(cfg)
        # no key -> 401
        r0 = c.post("/ocr", files={"file": ("a.png", _png(), "image/png")})
        assert r0.status_code == 401
        assert r0.json()["error"]["code"] == "unauthorized"
        # wrong key -> 401
        r1 = c.post("/ocr", files={"file": ("a.png", _png(), "image/png")},
                    headers={"X-API-Key": "wrong"})
        assert r1.status_code == 401
        # jobs endpoint protected too
        r2 = c.get("/jobs/whatever")
        assert r2.status_code == 401
        # correct key -> 200
        r3 = c.post("/ocr", files={"file": ("a.png", _png(), "image/png")},
                    headers={"X-API-Key": "s3cret"})
        assert r3.status_code == 200
        # health and metrics stay open
        assert c.get("/health").status_code == 200
        assert c.get("/metrics").status_code == 200


def test_no_api_key_by_default():
    with patch("ocr_service.api.tesseract_available", return_value=True), \
         patch("ocr_service.api.OcrPipeline.run", return_value=FAKE):
        c = _client()
        r = c.post("/ocr", files={"file": ("a.png", _png(), "image/png")})
        assert r.status_code == 200


def test_metrics_endpoint():
    with patch("ocr_service.api.tesseract_available", return_value=True):
        c = _client()
        c.get("/health")
        r = c.get("/metrics")
        assert r.status_code == 200
        assert "http_requests_total" in r.text
        assert "http_request_duration_ms" in r.text
        assert "prometheus" not in r.headers.get("content-type", "")  # text/plain
        assert "text/plain" in r.headers["content-type"]


PORT = 8123


@pytest.fixture()
def live_server(monkeypatch):
    """Real uvicorn server in a thread, with a deliberately slow pipeline."""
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
    server = uvicorn.Server(uvicorn.Config(build(cfg), host="127.0.0.1",
                                           port=PORT, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1)
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                break
        except OSError:
            time.sleep(0.1)
    else:
        pytest.fail("test server did not start")
    yield server
    server.should_exit = True
    thread.join(timeout=5)


def _post_async_job():
    boundary = "ocrtptest"
    body = (
        "--" + boundary + "\r\n"
        'Content-Disposition: form-data; name="file"; filename="a.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode() + _png() + (
        "\r\n--" + boundary + "--\r\n"
    ).encode()
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
    conn.request("POST", "/ocr?async=true", body=body,
                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    resp = conn.getresponse()
    return resp, resp.status


def test_health_responds_while_ocr_running(live_server):
    """Issue #20 acceptance: /health answers while an OCR job is running."""
    resp, status = _post_async_job()
    assert status == 202
    job_id = resp.json()["job_id"]

    t0 = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
    conn.request("GET", "/health")
    health_resp = conn.getresponse()
    health_ms = (time.time() - t0) * 1000
    assert health_resp.status == 200
    assert health_ms < 1000, f"/health took {health_ms:.0f} ms - event loop blocked?"

    deadline = time.time() + 15
    status_body = None
    while time.time() < deadline:
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
        conn.request("GET", f"/jobs/{job_id}")
        status_body = conn.getresponse().json()
        if status_body["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert status_body["status"] == "done"
    assert "OK" in status_body["result"]
