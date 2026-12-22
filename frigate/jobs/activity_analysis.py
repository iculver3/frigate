"""Private upload reservation, worker lifecycle, and ephemeral activity results."""

import fcntl
import logging
import os
import re
import stat
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4

from frigate.data_processing.common.fall_detection.contracts import (
    ClipJobAccepted,
    ClipJobResult,
    Coverage,
)
from frigate.jobs.activity_clip import ClipAnalyzer, ClipError

logger = logging.getLogger(__name__)

MAX_BYTES = 250 << 20


@dataclass
class _Job:
    result: ClipJobResult
    stop: Event = field(default_factory=Event)
    finished: float | None = None


class ClipJobs:
    """A single slot bounds raw media on disk across uploads, decoding, and cancel."""

    def __init__(
        self,
        root: Path | None = None,
        analyzer: ClipAnalyzer | None = None,
        *,
        max_bytes: int = MAX_BYTES,
        max_results: int = 64,
        ttl: float = 86400,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.root = root or Path(tempfile.gettempdir(), "frigate-activity-analysis")
        self.analyzer = analyzer or ClipAnalyzer()
        self.max_bytes, self.max_results, self.ttl = max_bytes, max_results, ttl
        self._clock = clock
        self._lock = Lock()
        self._fd: int | None = None
        self._active: str | None = None
        self._cleanup_failed = False
        self._jobs: dict[str, _Job] = {}
        self._pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="activity-clip"
        )

    def start(self) -> None:
        """Acquire the private directory before cleaning abandoned raw uploads."""
        self.root.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
                raise PermissionError("not a private upload directory")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for path in self.root.iterdir():
                if re.fullmatch(r"[0-9a-f]{32}\.mp4", path.name):
                    path.unlink()
        except OSError:
            os.close(fd)
            raise
        self._fd = fd

    def _expire(self) -> None:
        now = self._clock()
        for key, job in list(self._jobs.items()):
            if job.finished is not None and now - job.finished >= self.ttl:
                del self._jobs[key]

    def expire(self) -> None:
        """Discard expired metadata even if nobody polls the job."""
        with self._lock:
            self._expire()

    def reserve(self) -> tuple[str, Path]:
        """Reserve before consuming the first request byte; filenames are generated."""
        with self._lock:
            self._expire()
            if self._fd is None or self._cleanup_failed:
                raise ClipError("storage_unavailable", 503)
            if self._active is not None or len(self._jobs) >= self.max_results:
                raise ClipError("job_limit", 429)
            key = uuid4().hex
            path = self.root / f"{key}.mp4"
            path.touch(mode=0o600, exist_ok=False)
            self._active = key
            return key, path

    def abandon(self, key: str) -> None:
        """Release an upload that failed, timed out or disconnected before submit."""
        with self._lock:
            if self._active == key and key not in self._jobs:
                (self.root / f"{key}.mp4").unlink(missing_ok=True)
                self._active = None

    def submit(self, key: str) -> ClipJobAccepted:
        """Transfer the completed upload to the worker without a live job publisher."""
        with self._lock:
            if self._active != key or key in self._jobs:
                raise ClipError("job_not_found", 404)
            job = _Job(
                ClipJobResult(
                    id=key,
                    status="queued",
                    progress_percent=0,
                    coverage=Coverage(seen=0, analyzed=0, dropped=0),
                    classifiers=(),
                    incidents=(),
                )
            )
            self._jobs[key] = job
            self._pool.submit(self._run, key, job)
        return ClipJobAccepted(id=key)

    def _run(self, key: str, job: _Job) -> None:
        def update(result: ClipJobResult) -> None:
            with self._lock:
                job.result = result

        path = self.root / f"{key}.mp4"
        update(replace(job.result, status="running"))
        try:
            result = self.analyzer.run(path, key, job.stop, update)
        except ClipError as exc:
            result = replace(job.result, status="failed", error_code=exc.code)
        except Exception:
            # Do not log decoder stderr, user-supplied metadata, or provider inputs.
            logger.error("Offline activity analysis worker failed")
            result = replace(job.result, status="failed", error_code="analysis_failed")
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.error("Private activity media cleanup failed; refusing new uploads")
            with self._lock:
                self._cleanup_failed = True
            result = replace(result, status="failed", error_code="storage_unavailable")
        with self._lock:
            job.result = (
                replace(result, status="cancelled", error_code=None)
                if job.stop.is_set()
                else result
            )
            job.finished = self._clock()
            self._active = None

    def get(self, key: str, *, cancel: bool = False) -> ClipJobResult:
        """Poll an immutable snapshot or request cooperative cancellation."""
        with self._lock:
            self._expire()
            job = self._jobs.get(key)
            if job is None:
                raise ClipError("job_not_found", 404)
            if cancel and job.finished is None:
                job.stop.set()
            return job.result

    def delete(self, key: str) -> None:
        """Purge the result and immediately unlink raw input, including active jobs."""
        with self._lock:
            job = self._jobs.pop(key, None)
            if job is None:
                raise ClipError("job_not_found", 404)
            job.stop.set()
            (self.root / f"{key}.mp4").unlink(missing_ok=True)
            # The worker keeps the slot until it has released decoder and model state.

    def close(self) -> None:
        """Stop the worker before releasing the directory lock."""
        with self._lock:
            for job in self._jobs.values():
                job.stop.set()
        self._pool.shutdown(wait=True)
        if self._active is not None:
            self.abandon(self._active)
        self._jobs.clear()
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
