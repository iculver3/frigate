"""Admin-only, offline activity analysis of a single local MP4 upload."""

import asyncio
import logging
from contextlib import asynccontextmanager, contextmanager, suppress
from pathlib import Path
from typing import BinaryIO

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from frigate.api.auth import require_role
from frigate.data_processing.common.fall_detection.contracts import (
    ClipJobAccepted,
    ClipJobResult,
)
from frigate.jobs.activity_analysis import ClipJobs
from frigate.jobs.activity_clip import ClipAnalyzer, ClipError

logger = logging.getLogger(__name__)
MAX_ENVELOPE = 8192


def require_protected_admin(request: Request) -> None:
    """Internal-port requests have admin role but no authenticated identity."""
    if not request.app.frigate_config.auth.enabled or request.headers.get(
        "remote-user"
    ) in (None, "", "anonymous"):
        raise HTTPException(403, "protected_admin_required")


router = APIRouter(
    prefix="/activity-analysis/jobs",
    tags=["Activity analysis"],
    dependencies=[Depends(require_role(["admin"])), Depends(require_protected_admin)],
)


@asynccontextmanager
async def job_lifespan(app: FastAPI, analyzer: ClipAnalyzer | None):
    """Keep upload failures isolated from all other Frigate services."""
    jobs = ClipJobs(analyzer=analyzer)
    app.state.activity_clip_jobs = jobs
    try:
        await run_in_threadpool(jobs.start)
    except OSError:
        logger.error("Private activity analysis storage is unavailable")

    async def expire():
        while True:
            await asyncio.sleep(60)
            jobs.expire()

    task = asyncio.create_task(expire())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        await run_in_threadpool(jobs.close)


@contextmanager
def _http_errors():
    try:
        yield
    except ClipError as exc:
        raise HTTPException(exc.status, exc.code) from None
    except OSError:
        raise HTTPException(503, "storage_unavailable") from None


class _SingleFile:
    """Multipart callbacks write directly to the reserved private file, not a spool."""

    def __init__(self, out: BinaryIO, limit: int):
        self.out, self.limit = out, limit
        self.size = self.header_bytes = self.parts = 0
        self.name, self.value = bytearray(), bytearray()
        self.disposition: bytes | None = None
        self.ended = False

    def part(self) -> None:
        self.parts += 1
        if self.parts != 1:
            raise ClipError("invalid_upload")

    def header(self, buf: bytearray, data: bytes, start: int, end: int) -> None:
        self.header_bytes += end - start + 1
        if self.header_bytes > MAX_ENVELOPE:
            raise ClipError("invalid_upload")
        buf.extend(data[start:end])

    def header_end(self) -> None:
        if self.name.lower() == b"content-disposition":
            if self.disposition is not None:
                raise ClipError("invalid_upload")
            self.disposition = bytes(self.value)
        self.name.clear()
        self.value.clear()

    def ready(self) -> None:
        form, opts = parse_options_header(self.disposition)
        if (
            form != b"form-data"
            or opts.get(b"name") != b"clip"
            or not opts.get(b"filename")
        ):
            raise ClipError("invalid_upload")

    def write(self, data: bytes, start: int, end: int) -> None:
        self.size += end - start
        if self.size > self.limit:
            raise ClipError("upload_too_large", 413)
        self.out.write(memoryview(data)[start:end])

    def end(self) -> None:
        self.ended = True


async def _receive(request: Request, path: Path, limit: int, boundary: bytes) -> None:
    with path.open("wb") as file:
        part = _SingleFile(file, limit)
        parser = MultipartParser(
            boundary,
            {
                "on_part_begin": part.part,
                "on_header_field": lambda *args: part.header(part.name, *args),
                "on_header_value": lambda *args: part.header(part.value, *args),
                "on_header_end": part.header_end,
                "on_headers_finished": part.ready,
                "on_part_data": part.write,
                "on_end": part.end,
            },
        )
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > limit + MAX_ENVELOPE:
                raise ClipError("upload_too_large", 413)
            if chunk:
                await run_in_threadpool(parser.write, chunk)
        parser.finalize()
        if not part.ended or part.parts != 1 or not part.size:
            raise ClipError("invalid_upload")


@router.post(
    "",
    status_code=202,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["clip"],
                        "properties": {"clip": {"type": "string", "format": "binary"}},
                    }
                }
            },
        }
    },
)
async def submit_clip(request: Request) -> ClipJobAccepted:
    """Submit one MP4/H.264 clip (250 MiB, 10 min, 1080p, 60 FPS maximum). Requires built-in authentication; anonymous internal-port admins cannot submit."""
    jobs: ClipJobs = request.app.state.activity_clip_jobs
    content, options = parse_options_header(request.headers.get("content-type", ""))
    boundary = options.get(b"boundary", b"")
    if content != b"multipart/form-data" or not 0 < len(boundary) <= 70:
        raise HTTPException(415, "invalid_upload")
    with _http_errors():
        key, path = await run_in_threadpool(jobs.reserve)
        submitted = False
        try:
            async with asyncio.timeout(300):
                await _receive(request, path, jobs.max_bytes, boundary)
            accepted = jobs.submit(key)
            submitted = True
            return accepted
        except (MultipartParseError, ClientDisconnect):
            raise HTTPException(400, "invalid_upload") from None
        except TimeoutError:
            raise HTTPException(408, "upload_timeout") from None
        finally:
            if not submitted:
                await run_in_threadpool(jobs.abandon, key)


@router.get("/{job_id}")
def poll_clip(job_id: str, request: Request) -> ClipJobResult:
    """Return analysis progress, per-class assessments, coverage, and clip-relative incidents."""
    with _http_errors():
        return request.app.state.activity_clip_jobs.get(job_id)


@router.post("/{job_id}/cancel", status_code=202)
def cancel_clip(job_id: str, request: Request) -> ClipJobResult:
    """Request cancellation. Poll until the worker has released the media."""
    with _http_errors():
        return request.app.state.activity_clip_jobs.get(job_id, cancel=True)


@router.delete("/{job_id}", status_code=204)
def delete_clip(job_id: str, request: Request) -> Response:
    """Purge the raw upload and result; stop the worker if still active."""
    with _http_errors():
        request.app.state.activity_clip_jobs.delete(job_id)
        return Response(status_code=204)
