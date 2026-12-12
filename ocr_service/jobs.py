"""In-memory job store for async OCR processing (issue #20).

Jobs are held per process (no persistence yet; SQLite persistence is a
possible follow-up). Thread-safe: the store is mutated from worker threads
while request handlers read it from the event loop.
"""
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
ERROR = "error"


@dataclass
class Job:
    id: str
    filename: str
    output_mode: str = "text"
    save: bool = False
    status: str = QUEUED
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


class JobStore:
    """Small thread-safe job registry with bounded history."""

    def __init__(self, max_history: int = 100):
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._max_history = max_history

    def create(self, filename: str, output_mode: str = "text",
               save: bool = False) -> Job:
        job = Job(id=uuid.uuid4().hex, filename=filename or "upload",
                  output_mode=output_mode, save=save)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def set_running(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job and job.status == QUEUED:
                job.status = RUNNING

    def finish(self, job_id: str, result: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.status = DONE
                job.result = result
                job.finished_at = time.time()
                self._cleanup_locked()

    def fail(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.status = ERROR
                job.error = str(error)
                job.finished_at = time.time()
                self._cleanup_locked()

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def _cleanup_locked(self) -> None:
        """Drop oldest finished jobs when the history limit is exceeded."""
        overflow = len(self._jobs) - self._max_history
        if overflow <= 0:
            return
        finished = sorted(
            (j for j in self._jobs.values() if j.status in (DONE, ERROR)),
            key=lambda j: j.finished_at or 0)
        for job in finished[:overflow]:
            self._jobs.pop(job.id, None)
