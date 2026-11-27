"""File-only detection and analysis. Nothing here writes to Frigate live sinks."""

import math
import os
import select
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Protocol

import numpy as np

from frigate.data_processing.common.fall_detection.contracts import (
    Activity,
    ActivityEngine,
    ActivityIncident,
    Assessment,
    Box,
    ClipJobResult,
    ClipObjectResults,
    ClipObjectSummary,
    Coverage,
    ObservationResult,
    SourceKey,
    TrackKey,
    TrackSample,
    Verdict,
)
from frigate.jobs import activity_decode as decoder

if TYPE_CHECKING:
    from frigate.detectors.detector_config import BaseDetectorConfig, ModelConfig

ACTIONS: tuple[Activity, ...] = ("possible_fall", "possible_slip")
MAX_OBJECT_LABELS = 256
MAX_LABEL_LENGTH = 128


@dataclass(frozen=True, slots=True)
class FileDetections:
    """Actual primary detections for one sampled frame and separately tracked people."""

    people: dict[str, Box]
    objects: tuple[tuple[str, float], ...]


class ClipError(Exception):
    """Stable non-sensitive error code suitable for the API."""

    def __init__(self, code: str, status: int = 422) -> None:
        super().__init__(code)
        self.code, self.status = code, status


class FileTracker(Protocol):
    def update(self, rgb: np.ndarray, pts: float) -> FileDetections | dict[str, Box]:
        """A track-only source supplies a map and makes no primary-detection claims."""
        ...


class Detector(Protocol):
    def detect(self, tensor_input: np.ndarray, threshold: float) -> Sequence:
        """Use the Frigate ObjectDetector normalized YXYX result format."""
        ...


class FrigateFileTracker:
    """Full-frame Frigate detections associated with the static Norfair metric."""

    def __init__(
        self, detector: Detector, model: "ModelConfig", *, min_score: float = 0.7
    ) -> None:
        from norfair.filter import OptimizedKalmanFilterFactory
        from norfair.tracker import Tracker

        from frigate.track.norfair_tracker import frigate_distance

        self.detector = detector
        self.model = model
        self.min_score = min_score
        self.tracker = Tracker(
            distance_function=frigate_distance,
            distance_threshold=2.5,
            initialization_delay=2,
            hit_counter_max=5,
            filter_factory=OptimizedKalmanFilterFactory(R=3.4),
        )

    @classmethod
    def from_local_model(
        cls, config: "BaseDetectorConfig", *, min_score: float = 0.7
    ) -> "FrigateFileTracker":
        """Construct a job-owned synchronous detector from an already local model."""
        from frigate.object_detection.base import LocalObjectDetector

        model = config.model
        if model is None or not model.path or not Path(model.path).is_file():
            raise ClipError("detector_unavailable", 503)
        detector = LocalObjectDetector(detector_config=config)
        detector.labels = model.merged_labelmap
        return cls(detector, model, min_score=min_score)

    def update(self, rgb: np.ndarray, pts: float) -> FileDetections:
        """Use measured boxes, not predicted positions, for activity evidence."""
        import cv2
        from norfair.tracker import Detection

        from frigate.util.object import create_tensor_input

        height, width = rgb.shape[:2]
        # Frigate detector regions are square with I420 chroma aligned to four
        # pixels. Its existing input builder preserves the configured colorspace.
        frame = cv2.copyMakeBorder(
            rgb, 0, -height % 4, 0, -width % 4, cv2.BORDER_CONSTANT
        )
        side = max(frame.shape[:2])
        yuv = cv2.cvtColor(frame, cv2.COLOR_RGB2YUV_I420)
        tensor = create_tensor_input(yuv, self.model, (0, 0, side, side))
        detections = []
        objects = []
        for label, score, yxyx in self.detector.detect(tensor, self.min_score):
            if (
                not isinstance(label, str)
                or not label
                or not self.min_score <= score <= 1
                or not np.isfinite(yxyx).all()
            ):
                continue
            y1, x1, y2, x2 = np.clip(yxyx, 0, 1)
            box = (
                min(width, float(x1 * side)),
                min(height, float(y1 * side)),
                min(width, float(x2 * side)),
                min(height, float(y2 * side)),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            objects.append((label, float(score)))
            if label == "person":
                detections.append(
                    Detection(np.array(box).reshape(2, 2), data=(pts, box))
                )
        tracks = self.tracker.update(detections=detections)
        people = {
            str(obj.id): obj.last_detection.data[1]
            for obj in tracks
            if obj.last_detection.data[0] == pts
        }
        return FileDetections(people=people, objects=tuple(objects))


@dataclass(frozen=True)
class ClipProviders:
    """Job resources. Nonblocking slot() yields True while holding an inference lease."""

    tracker: FileTracker
    engine: ActivityEngine
    slot: Callable[[], AbstractContextManager[bool]]
    initial: tuple[Assessment, ...] = ()


def assessments(verdict: Verdict) -> tuple[Assessment, ...]:
    """Construct per-class abstentions without inventing model versions."""
    return tuple(
        Assessment(action=a, verdict=verdict, model_version=None) for a in ACTIONS
    )


class _Sink:
    def __init__(self, job: str, initial: tuple[Assessment, ...]) -> None:
        self.job = job
        self.initial = {a.action: a for a in initial}
        self.finished: dict[Activity, Assessment] = {}
        self.current: dict[TrackKey, dict[Activity, Assessment]] = {}
        self.incidents: dict[str, ActivityIncident] = {}
        self.seen = self.dropped = 0
        self.frames = 0
        self.labels: dict[str, ClipObjectSummary] = {}
        self.labels_truncated = False

    def detected(self, frame: FileDetections, pts: float) -> None:
        """Count detector boxes on sampled frames, not tracks or unique objects."""
        self.frames += 1
        for label, score in frame.objects:
            previous = self.labels.get(label)
            if previous is None and (
                len(self.labels) >= MAX_OBJECT_LABELS or len(label) > MAX_LABEL_LENGTH
            ):
                self.labels_truncated = True
                continue
            self.labels[label] = ClipObjectSummary(
                label=label,
                detections=previous.detections + 1 if previous else 1,
                max_confidence=max(previous.max_confidence, score)
                if previous
                else score,
                first_s=previous.first_s if previous else pts,
                last_s=pts,
            )

    @staticmethod
    def _candidate(a: Assessment) -> tuple[float, float] | None:
        if (
            a.action == "possible_fall"
            and a.verdict == "unvalidated"
            and a.evidence_score is not None
            and 0 <= a.evidence_score <= 1
            and a.onset_s is not None
            and math.isfinite(a.onset_s)
            and a.onset_s >= 0
        ):
            return a.evidence_score, -a.onset_s
        return None

    @classmethod
    def _retain(cls, prev: Assessment, new: Assessment) -> bool:
        """Keep positives and the strongest experimental candidate across all windows."""
        if prev.verdict == "positive" or (
            prev.action == "possible_fall"
            and prev.verdict == "unvalidated"
            and new.verdict == "insufficient_evidence"
        ):
            return True
        before, after = cls._candidate(prev), cls._candidate(new)
        return (
            new.verdict != "positive"
            and before is not None
            and (after is None or before >= after)
        )

    def take(self, key: TrackKey, output: ObservationResult) -> None:
        summary = self.current.setdefault(key, {})
        for a in output.assessments:
            floor = self.initial.get(a.action)
            # A versionless abstention can come from the engine before scoring.
            # Only then use the loaded model's no-evidence status.
            if (
                a.verdict == "insufficient_evidence"
                and a.model_version is None
                and floor
                and floor.verdict
                in ("unavailable", "unvalidated", "insufficient_evidence")
            ):
                a = floor
            prev = summary.get(a.action)
            if prev is None or not self._retain(prev, a):
                summary[a.action] = a
        for incident in output.incidents:
            if (incident.source_kind, incident.source_id, incident.track_id) != key:
                raise ClipError("invalid_result")
            previous = self.incidents.get(incident.incident_id)
            if previous and (previous.track_id, previous.action) != (
                incident.track_id,
                incident.action,
            ):
                raise ClipError("invalid_result")
            if previous and previous.status != "active" and incident.status == "active":
                continue
            if previous is None and len(self.incidents) >= 128:
                raise ClipError("result_limit")
            self.incidents[incident.incident_id] = incident

    def end(self, key: TrackKey, engine: ActivityEngine) -> None:
        self.take(key, engine.end_track(key))
        self.combine(self.finished, self.current.pop(key))

    def combine(
        self, acc: dict[Activity, Assessment], track: dict[Activity, Assessment]
    ) -> None:
        # An inadequately observed track cannot be hidden by another negative.
        priority = (
            "negative",
            "insufficient_evidence",
            "unvalidated",
            "unavailable",
            "positive",
        )
        for a in assessments("insufficient_evidence"):
            a = track.get(a.action, self.initial.get(a.action, a))
            prev = acc.get(a.action)
            if prev is None or (
                not self._retain(prev, a)
                and (
                    self._candidate(a) is not None
                    or priority.index(a.verdict) >= priority.index(prev.verdict)
                )
            ):
                acc[a.action] = a

    def result(self, percent: float) -> ClipJobResult:
        classes = []
        all_tracks = self.finished.copy()
        for track in self.current.values():
            self.combine(all_tracks, track)
        for fallback in assessments("insufficient_evidence"):
            a = all_tracks.get(
                fallback.action, self.initial.get(fallback.action, fallback)
            )
            if self.dropped and a.verdict == "negative":
                a = replace(fallback, model_version=a.model_version)
            classes.append(a)
        return ClipJobResult(
            id=self.job,
            status="running",
            progress_percent=percent,
            coverage=Coverage(
                seen=self.seen, analyzed=self.seen - self.dropped, dropped=self.dropped
            ),
            classifiers=tuple(classes),
            incidents=tuple(self.incidents.values()),
            objects=ClipObjectResults(
                detector_ran=self.frames > 0,
                sampled_frames=self.frames,
                labels=tuple(
                    sorted(
                        self.labels.values(),
                        key=lambda label: (-label.detections, label.label),
                    )
                ),
                truncated=self.labels_truncated,
            ),
        )


def _sample(
    rgb: np.ndarray, job: str, track: str, pts: float, box: Box
) -> TrackSample | None:
    h, w = rgb.shape[:2]
    if not all(map(math.isfinite, box)):
        return None
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        return None
    px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    left, top = max(0, math.floor(x1 - px)), max(0, math.floor(y1 - py))
    right, bottom = min(w, math.ceil(x2 + px)), min(h, math.ceil(y2 + py))
    return TrackSample(
        source_kind="upload",
        source_id=job,
        track_id=track,
        source_time_s=pts,
        box_xyxy_px=box,
        crop=rgb[top:bottom, left:right].copy(order="C"),
        crop_to_frame_transform=(1, 0, left, 0, 1, top),
    )


@contextmanager
def _frames(
    path: Path, hz: float, check: Callable[[], None], *, pixels_required: bool
) -> Iterator[Iterator[tuple[float, float, np.ndarray | None]]]:
    with (
        path.open("rb") as clip,
        subprocess.Popen(
            [
                sys.executable,
                "-I",
                decoder.__file__,
                str(hz),
                "pixels" if pixels_required else "validate",
            ],
            stdin=clip,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        ) as proc,
    ):
        assert proc.stdout
        fd = proc.stdout.fileno()

        def read(size: int, *, eof: bool = False) -> bytearray:
            buf = bytearray()
            while len(buf) < size:
                check()
                if not select.select([fd], [], [], 0.2)[0]:
                    continue
                chunk = os.read(fd, min(1 << 20, size - len(buf)))
                if not chunk:
                    if proc.wait(timeout=2) == 2:
                        raise ClipError("decoder_unavailable", 503)
                    if buf or not eof or proc.returncode:
                        raise ClipError("invalid_media")
                    break
                buf.extend(chunk)
            return buf

        def frames() -> Iterator[tuple[float, float, np.ndarray | None]]:
            w, h, duration = decoder.HEADER.unpack(read(decoder.HEADER.size))
            decoder.check_size(w, h)
            while raw := read(decoder.PTS.size, eof=True):
                (pts,) = decoder.PTS.unpack(raw)
                pixels = (
                    np.frombuffer(read(w * h * 3), dtype=np.uint8).reshape(h, w, 3)
                    if pixels_required
                    else None
                )
                yield pts, duration, pixels

        try:
            yield frames()
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


class ClipAnalyzer:
    """Synchronous single-worker adapter with injectable scheduled inference."""

    def __init__(
        self,
        providers: Callable[[], ClipProviders] | None = None,
        *,
        sample_hz: float = 5,
        timeout: float = 900,
        startup_slot: Callable[[], AbstractContextManager[bool]] | None = None,
    ) -> None:
        if not 0 < sample_hz <= decoder.MAX_FPS:
            raise ValueError("invalid sample rate")
        self.providers, self.sample_hz, self.timeout = providers, sample_hz, timeout
        self.startup_slot = startup_slot or (lambda: nullcontext(True))

    def run(
        self,
        path: Path,
        job: str,
        stop: Event,
        progress: Callable[[ClipJobResult], None],
    ) -> ClipJobResult:
        """Analyze source-timed frames. Flush active track windows only at EOF."""
        deadline = time.monotonic() + self.timeout

        def check() -> None:
            if stop.is_set():
                raise ClipError("cancelled")
            if time.monotonic() >= deadline:
                raise ClipError("analysis_timeout")

        @contextmanager
        def admit(slot: Callable[[], AbstractContextManager[bool]]) -> Iterator[None]:
            while True:
                check()
                with slot() as granted:
                    if granted:
                        yield
                        return
                stop.wait(0.1)

        source = SourceKey("upload", job)
        providers: ClipProviders | None = None
        sink = _Sink(job, assessments("unavailable"))
        try:
            with _frames(
                path, self.sample_hz, check, pixels_required=self.providers is not None
            ) as frames:
                for pts, duration, rgb in frames:
                    check()
                    percent = min(99, pts / duration * 100)
                    if self.providers is None or rgb is None:
                        progress(sink.result(percent))
                        continue
                    if providers is None:
                        with admit(self.startup_slot):
                            providers = self.providers()
                        sink = _Sink(job, providers.initial)
                    with admit(providers.slot):
                        frame = providers.tracker.update(rgb, pts)
                    if isinstance(frame, FileDetections):
                        sink.detected(frame, pts)
                        boxes = frame.people
                    else:
                        boxes = frame
                    if len(boxes) > 128:
                        raise ClipError("track_limit")
                    keys = {TrackKey("upload", job, track) for track in boxes}
                    for key in sink.current.keys() - keys:
                        with admit(providers.slot):
                            sink.end(key, providers.engine)
                    for track, box in boxes.items():
                        check()
                        sink.seen += 1
                        sample = _sample(rgb, job, track, pts, box)
                        # An overlapping person in the crop cannot safely
                        # be assigned this track's single-person pose.
                        if sample is None or any(
                            other != track and _intersects_crop(sample, other_box)
                            for other, other_box in boxes.items()
                        ):
                            sink.dropped += 1
                            continue
                        with admit(providers.slot):
                            sink.take(sample.key, providers.engine.observe(sample))
                    progress(sink.result(percent))
            if providers is not None:
                for key in tuple(sink.current):
                    with admit(providers.slot):
                        sink.end(key, providers.engine)
            return replace(sink.result(100), status="success")
        finally:
            if providers is not None:
                providers.engine.reset(source)


def _intersects_crop(sample: TrackSample, box: Box) -> bool:
    x, y = sample.crop_to_frame_transform[2::3]
    height, width = sample.crop.shape[:2]
    return box[0] < x + width and box[2] > x and box[1] < y + height and box[3] > y
