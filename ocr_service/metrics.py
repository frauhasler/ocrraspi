"""Lightweight Prometheus-style metrics (issue #23).

Hand-rolled on purpose: no external dependency, exposition in the standard
Prometheus text format. Thread-safe; updated from middleware and job store.
"""
import threading
from typing import Dict, Tuple

LATENCY_BUCKETS_MS = (10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000)


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: Dict[Tuple[str, int], int] = {}
        self._latency_count = 0
        self._latency_sum = 0.0
        self._latency_buckets = [0] * (len(LATENCY_BUCKETS_MS) + 1)
        self._jobs: Dict[str, int] = {}
        self._rate_limited: Dict[str, int] = {}
        self._detector_available = 0

    # -- recorders ----------------------------------------------------------
    def inc_request(self, method: str, status: int) -> None:
        with self._lock:
            self._requests[(method.upper(), status)] = \
                self._requests.get((method.upper(), status), 0) + 1

    def observe_latency(self, duration_ms: float) -> None:
        with self._lock:
            self._latency_count += 1
            self._latency_sum += duration_ms
            # record into exactly ONE band; render() builds the cumulative
            # buckets. Incrementing every matching band here (and cumulating
            # again in render) would double-count.
            for i, bound in enumerate(LATENCY_BUCKETS_MS):
                if duration_ms <= bound:
                    self._latency_buckets[i] += 1
                    break
            else:
                # above the largest bound -> +Inf band only
                self._latency_buckets[-1] += 1

    def inc_job(self, status: str) -> None:
        with self._lock:
            self._jobs[status] = self._jobs.get(status, 0) + 1

    def inc_rate_limited(self, client_ip: str) -> None:
        with self._lock:
            self._rate_limited[client_ip] = \
                self._rate_limited.get(client_ip, 0) + 1

    def set_detector_available(self, value: int) -> None:
        self._detector_available = 1 if value else 0

    # -- exposition -----------------------------------------------------------
    def render(self) -> str:
        with self._lock:
            lines = []
            lines.append("# HELP http_requests_total Total HTTP requests.")
            lines.append("# TYPE http_requests_total counter")
            for (method, status), count in sorted(self._requests.items(),
                                                  key=lambda kv: str(kv[0])):
                lines.append(f'http_requests_total{{method="{method}",'
                             f'status="{status}"}} {count}')
            lines.append("# HELP http_request_duration_ms HTTP request duration.")
            lines.append("# TYPE http_request_duration_ms histogram")
            cumulative = 0
            for i, bound in enumerate(LATENCY_BUCKETS_MS):
                cumulative += self._latency_buckets[i]
                lines.append(f'http_request_duration_ms_bucket{{le="{bound}"}} '
                             f'{cumulative}')
            cumulative += self._latency_buckets[-1]  # overflow band
            lines.append(f'http_request_duration_ms_bucket{{le="+Inf"}} '
                         f'{cumulative}')
            lines.append(f"http_request_duration_ms_sum {self._latency_sum:.3f}")
            lines.append(f"http_request_duration_ms_count {self._latency_count}")
            lines.append("# HELP ocr_jobs_total OCR jobs by status.")
            lines.append("# TYPE ocr_jobs_total counter")
            for status, count in sorted(self._jobs.items()):
                lines.append(f'ocr_jobs_total{{status="{status}"}} {count}')
            lines.append("# HELP ocr_rate_limited_total OCR requests rejected by rate limiting.")
            lines.append("# TYPE ocr_rate_limited_total counter")
            for client_ip, count in sorted(self._rate_limited.items()):
                escaped_ip = client_ip.replace("\\", "\\\\").replace(
                    '"', '\\"').replace("\n", "\\n")
                lines.append(f'ocr_rate_limited_total{{client_ip="{escaped_ip}"}} '
                             f'{count}')
            lines.append("# HELP ocr_detector_available 1 if the active detector backend is available.")
            lines.append("# TYPE ocr_detector_available gauge")
            lines.append(f"ocr_detector_available {self._detector_available}")
            return "\n".join(lines) + "\n"
