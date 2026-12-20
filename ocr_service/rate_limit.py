"""In-memory token-bucket rate limiting for OCR uploads."""
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional


@dataclass
class _ClientState:
    minute_tokens: float
    hour_tokens: float
    updated_at: float


class RateLimiter:
    """Thread-safe per-client token buckets using a monotonic clock."""

    def __init__(self, per_minute: int, per_hour: int,
                 clock: Callable[[], float] = time.monotonic):
        if per_minute <= 0 or per_hour <= 0:
            raise ValueError("rate limits must be positive")
        self._per_minute = per_minute
        self._per_hour = per_hour
        self._clock = clock
        self._clients: Dict[str, _ClientState] = {}
        self._lock = threading.Lock()
        self._last_cleanup = clock()

    def check(self, client_ip: str) -> Optional[int]:
        """Consume capacity or return the seconds until the next request is allowed."""
        now = self._clock()
        with self._lock:
            self._cleanup_locked(now)
            state = self._clients.get(client_ip)
            if state is None:
                state = _ClientState(float(self._per_minute),
                                     float(self._per_hour), now)
                self._clients[client_ip] = state

            elapsed = max(0.0, now - state.updated_at)
            state.minute_tokens = min(
                float(self._per_minute),
                state.minute_tokens + elapsed * self._per_minute / 60.0)
            state.hour_tokens = min(
                float(self._per_hour),
                state.hour_tokens + elapsed * self._per_hour / 3600.0)
            state.updated_at = now

            minute_wait = self._token_wait(state.minute_tokens,
                                           self._per_minute, 60.0)
            hour_wait = self._token_wait(state.hour_tokens,
                                         self._per_hour, 3600.0)
            retry_after = max(minute_wait, hour_wait)
            if retry_after > 0:
                return max(1, math.ceil(retry_after))

            state.minute_tokens -= 1.0
            state.hour_tokens -= 1.0
            return None

    @staticmethod
    def _token_wait(tokens: float, limit: int, window_seconds: float) -> float:
        if tokens >= 1.0:
            return 0.0
        return (1.0 - tokens) * window_seconds / limit

    def _cleanup_locked(self, now: float) -> None:
        if now - self._last_cleanup < 60.0:
            return
        self._last_cleanup = now
        stale = [client_ip for client_ip, state in self._clients.items()
                 if now - state.updated_at >= 3600.0]
        for client_ip in stale:
            del self._clients[client_ip]
