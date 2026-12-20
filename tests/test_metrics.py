"""Metrics unit tests (issue #23)."""
from ocr_service.metrics import Metrics


def test_request_and_latency():
    m = Metrics()
    m.inc_request("GET", 200)
    m.inc_request("get", 200)
    m.inc_request("POST", 413)
    m.observe_latency(5)
    m.observe_latency(120)
    m.inc_job("done")
    m.inc_rate_limited("192.0.2.1")
    m.set_detector_available(1)
    text = m.render()
    assert 'http_requests_total{method="GET",status="200"} 2' in text
    assert 'http_requests_total{method="POST",status="413"} 1' in text
    assert "http_request_duration_ms_count 2" in text
    assert 'ocr_jobs_total{status="done"} 1' in text
    assert 'ocr_rate_limited_total{client_ip="192.0.2.1"} 1' in text
    assert "ocr_detector_available 1" in text
    assert text.endswith("\n")


def test_latency_buckets_cumulative():
    m = Metrics()
    m.observe_latency(30)   # <= 50 bucket
    m.observe_latency(900)  # <= 1000 bucket
    text = m.render()
    assert 'http_request_duration_ms_bucket{le="50"} 1' in text
    assert 'http_request_duration_ms_bucket{le="1000"} 2' in text
    assert 'http_request_duration_ms_bucket{le="+Inf"} 2' in text
