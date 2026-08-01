"""Background OCR jobs.

Recognition runs at roughly a page per minute on CPU, which is far longer than
a client will hold a tool call open. Work is therefore queued and polled.

Jobs execute one at a time. Kraken saturates the CPU on a single page, so
running several concurrently would only trade throughput for latency.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from .config import JOBS_DIR


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED}


@dataclass
class Job:
    """One queued or completed OCR run."""

    job_id: str
    kind: str
    params: dict[str, Any]
    state: JobState = JobState.QUEUED
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    pages_completed: int = 0
    pages_requested: int = 0
    current_page: int | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    _cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def work_dir(self) -> Path:
        return JOBS_DIR / self.job_id

    def summary(self) -> dict[str, Any]:
        """Status view. Deliberately excludes recognized text, which can be large."""
        elapsed = None
        if self.started_at is not None:
            end = self.finished_at if self.finished_at is not None else time.time()
            elapsed = round(end - self.started_at, 1)

        progress = None
        if self.pages_requested:
            progress = round(100.0 * self.pages_completed / self.pages_requested, 1)

        eta_seconds = None
        if (
            self.state is JobState.RUNNING
            and self.pages_completed
            and elapsed
            and self.pages_requested > self.pages_completed
        ):
            per_page = elapsed / self.pages_completed
            eta_seconds = round(
                per_page * (self.pages_requested - self.pages_completed)
            )

        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "kind": self.kind,
            "state": self.state.value,
            "params": self.params,
            "pages_completed": self.pages_completed,
            "pages_requested": self.pages_requested,
            "percent_complete": progress,
            "current_page": self.current_page,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta_seconds,
            "error": self.error,
        }
        if self.state is JobState.COMPLETED and self.result:
            payload["character_count"] = len(self.result.get("text", ""))
            payload["text_path"] = self.result.get("text_path")
        return payload

    def persist(self) -> None:
        """Write status (and text, when finished) so results outlive the process."""
        try:
            self.work_dir.mkdir(parents=True, exist_ok=True)
            record = self.summary()
            record["created_at"] = self.created_at
            record["started_at"] = self.started_at
            record["finished_at"] = self.finished_at
            if self.state is JobState.COMPLETED and self.result:
                record["text"] = self.result.get("text", "")
                record["pages"] = self.result.get("pages", [])
            (self.work_dir / "job.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
        except OSError:
            # Persistence is a convenience; never fail a job over it.
            pass


class JobRegistry:
    """Thread-safe job store with a single background worker."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._runners: dict[str, Callable[[Job], dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[str] = queue.Queue()
        self._worker: threading.Thread | None = None

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(
            target=self._run_forever,
            name="ugaritic-ocr-worker",
            daemon=True,
        )
        self._worker.start()

    def submit(
        self,
        *,
        kind: str,
        params: dict[str, Any],
        pages_requested: int,
        run: Callable[[Job], dict[str, Any]],
    ) -> Job:
        job = Job(
            job_id=uuid.uuid4().hex[:12],
            kind=kind,
            params=params,
            pages_requested=pages_requested,
        )
        with self._lock:
            self._jobs[job.job_id] = job
            self._runners[job.job_id] = run
        job.persist()
        self._queue.put(job.job_id)
        self._ensure_worker()
        return job

    def _run_forever(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                self._execute(job_id)
            finally:
                self._queue.task_done()

    def _execute(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            runner = self._runners.pop(job_id, None)
        if job is None or runner is None:
            return
        if job._cancel.is_set():
            job.state = JobState.CANCELLED
            job.finished_at = time.time()
            job.persist()
            return

        job.state = JobState.RUNNING
        job.started_at = time.time()
        job.persist()
        try:
            result = runner(job)
            job.result = result
            job.state = (
                JobState.CANCELLED if result.get("cancelled") else JobState.COMPLETED
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller verbatim
            job.state = JobState.FAILED
            job.error = f"{type(exc).__name__}: {exc}"
            job.result = {"traceback": traceback.format_exc(limit=5)}
        finally:
            job.finished_at = time.time()
            job.persist()

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, *, state: JobState | None = None, limit: int = 20) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        if state is not None:
            jobs = [job for job in jobs if job.state is state]
        jobs.sort(key=lambda job: job.created_at, reverse=True)
        return jobs[:limit]

    def cancel(self, job_id: str) -> Job | None:
        job = self.get(job_id)
        if job is None or job.state.terminal:
            return job
        job._cancel.set()
        if job.state is JobState.QUEUED:
            job.state = JobState.CANCELLED
            job.finished_at = time.time()
            job.persist()
        return job


REGISTRY = JobRegistry()
