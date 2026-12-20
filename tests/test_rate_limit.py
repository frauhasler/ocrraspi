"""Unit tests for in-memory OCR rate limiting (issue #44)."""
import pytest

from ocr_service.rate_limit import RateLimiter


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_minute_bucket_refills():
    clock = _Clock()
    limiter = RateLimiter(per_minute=2, per_hour=100, clock=clock)
    assert limiter.check("192.0.2.1") is None
    assert limiter.check("192.0.2.1") is None
    assert limiter.check("192.0.2.1") == 30
    clock.now = 30.0
    assert limiter.check("192.0.2.1") is None


def test_hour_limit_returns_retry_after():
    clock = _Clock()
    limiter = RateLimiter(per_minute=10, per_hour=1, clock=clock)
    assert limiter.check("192.0.2.1") is None
    assert limiter.check("192.0.2.1") == 3600


def test_clients_have_independent_buckets():
    clock = _Clock()
    limiter = RateLimiter(per_minute=1, per_hour=2, clock=clock)
    assert limiter.check("192.0.2.1") is None
    assert limiter.check("192.0.2.1") == 60
    assert limiter.check("192.0.2.2") is None


def test_stale_clients_are_removed():
    clock = _Clock()
    limiter = RateLimiter(per_minute=1, per_hour=1, clock=clock)
    assert limiter.check("192.0.2.1") is None
    clock.now = 3601.0
    assert limiter.check("192.0.2.2") is None
    assert set(limiter._clients) == {"192.0.2.2"}


@pytest.mark.parametrize("per_minute,per_hour", [(0, 1), (1, 0), (-1, 1)])
def test_limits_must_be_positive(per_minute, per_hour):
    with pytest.raises(ValueError, match="rate limits must be positive"):
        RateLimiter(per_minute=per_minute, per_hour=per_hour)
