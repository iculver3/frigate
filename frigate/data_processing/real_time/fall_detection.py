"""Deferred activity analysis on confirmed people in the video frame stream."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from frigate.data_processing.common.fall_detection.contracts import (
    ActivityEngine,
    ActivityIncident,
    Affine,
    ObservationResult,
    SourceKey,
    TrackKey,
    TrackSample,
)

if TYPE_CHECKING:
    from frigate.config.fall_detection import (
        CameraFallDetectionConfig,
        FallDetectionConfig,
    )

logger = logging.getLogger(__name__)

MAX_TRACKS = 128
MAX_PENDING = 8
MAX_RESULTS = 256
MAX_CROP_SIDE = 640


def create_live_engine(config: FallDetectionConfig) -> ActivityEngine:
    """Load only local approved models, on the worker, never on the camera loop."""
    from frigate.data_processing.common.fall_detection.engine import PoseActivityEngine
    from frigate.data_processing.common.fall_detection.live_classifier import (
        ExperimentalLiveFallClassifier,
    )
    from frigate.data_processing.common.fall_detection.model import load_pose_estimator
    from frigate.data_processing.common.fall_detection.slip import SlipClassifier

    if not config.pose_model_path:
        raise ValueError("No local pose model configured")
    estimator = load_pose_estimator(
        config.pose_model_path, config.device, min_confidence=config.min_confidence
    )
    slip = SlipClassifier()
    if config.slip_manifest_path:
        try:
            slip = SlipClassifier.load(config.slip_manifest_path, device=config.device)
        except Exception:
            # An unavailable slip model must not disable the independent fall scorer.
            logger.exception("Local slip classifier unavailable")
    engine: ActivityEngine = PoseActivityEngine(
        estimator,
        fall_classifier=ExperimentalLiveFallClassifier()
        if config.experimental_live_fall
        else None,
        slip_classifier=slip,
        max_gap_s=config.max_gap_s,
        history_s=config.history_s,
        cooldown_s=config.cooldown_s,
        max_tracks=MAX_TRACKS,
    )
    return engine


def _region(
    height: int, width: int, box: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) / 8, (y2 - y1) / 8
    left = max(0, math.floor((x1 - dx) / 2) * 2)
    top = max(0, math.floor((y1 - dy) / 2) * 2)
    right = min(width, math.ceil((x2 + dx) / 2) * 2)
    bottom = min(height, math.ceil((y2 + dy) / 2) * 2)
    return left, top, right, bottom


def _crop(
    frame: np.ndarray, region: tuple[int, int, int, int]
) -> tuple[np.ndarray, Affine]:
    """Copy a chroma-aligned I420 region and return RGB plus its inverse scale."""
    height, width = frame.shape[0] * 2 // 3, frame.shape[1]
    left, top, right, bottom = region
    w, h = right - left, bottom - top
    # I420 U and V planes are packed contiguously at half luma resolution.
    chroma = frame[height:].reshape(2, height // 2, width // 2)
    scale = min(1, MAX_CROP_SIDE / max(w, h))
    ow, oh = max(2, round(w * scale / 2) * 2), max(2, round(h * scale / 2) * 2)
    packed = np.empty((oh * 3 // 2, ow), np.uint8)
    uv = packed[oh:].reshape(2, oh // 2, ow // 2)
    yuv = chroma[:, top // 2 : bottom // 2, left // 2 : right // 2]
    for src, dst in (
        (frame[top:bottom, left:right], packed[:oh]),
        (yuv[0], uv[0]),
        (yuv[1], uv[1]),
    ):
        if src.shape == dst.shape:
            dst[:] = src
        else:
            cv2.resize(
                src, (dst.shape[1], dst.shape[0]), dst=dst, interpolation=cv2.INTER_AREA
            )
    rgb = cv2.cvtColor(packed, cv2.COLOR_YUV2RGB_I420)
    return rgb, (w / ow, 0.0, float(left), 0.0, h / oh, float(top))


@dataclass
class _Track:
    last_time: float
    last_seen: float
    shadow: bool
    published: dict[str, ActivityIncident] = field(default_factory=dict)
    delivered: set[str] = field(default_factory=set)


@dataclass
class _Work:
    sample: TrackSample
    track: _Track
    deadline: float


class LiveActivityProcessor:
    """One worker owns the engine; the maintainer alone owns ZMQ and frame slots."""

    def __init__(
        self,
        config: FallDetectionConfig,
        *,
        engine_factory: Callable[
            [FallDetectionConfig], ActivityEngine
        ] = create_live_engine,
        wall_time: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._factory = engine_factory
        self._wall = wall_time
        self._clock = monotonic
        self._condition = threading.Condition()
        self._stopped = False
        self._pending: OrderedDict[TrackKey, _Work] = OrderedDict()
        self._tracks: dict[TrackKey, _Track] = {}
        self._owned: dict[TrackKey, _Track] = {}
        self._reset: set[str] = set()
        self._frames: dict[str, float] = {}
        self._results: deque[tuple[_Track, ActivityIncident]] = deque()
        self._stats: dict[str, dict[str, Any]] = {}
        self._failed = False
        self._worker = threading.Thread(
            target=self._run, daemon=True, name="live_activity"
        )
        self._worker.start()

    def _status(self, camera: str) -> dict[str, Any]:
        return self._stats.setdefault(
            camera,
            {
                "seen": 0,
                "analyzed": 0,
                "dropped": 0,
                "classifiers": {},
            },
        )

    def status(self) -> dict[str, dict[str, Any]]:
        """Snapshot camera-scoped coverage and per-class verdicts for telemetry."""
        with self._condition:
            return {
                cam: {**s, "classifiers": s["classifiers"].copy()}
                for cam, s in self._stats.items()
            }

    def reset(self, camera: str) -> None:
        """Invalidate copies and in-flight work before a camera changes or restarts."""
        with self._condition:
            kept: deque[tuple[_Track, ActivityIncident]] = deque()
            for track, incident in self._results:
                if (
                    incident.source_id == camera
                    and incident.incident_id not in track.delivered
                ):
                    track.published.pop(incident.incident_id, None)
                else:
                    kept.append((track, incident))
            self._results = kept
            if any(k.source_id == camera for k in self._owned):
                self._reset.add(camera)
            for key in [k for k in self._tracks if k.source_id == camera]:
                self._tracks.pop(key)
                self._pending.pop(key, None)
            self._frames.pop(camera, None)
            self._stats.pop(camera, None)
            self._condition.notify()

    def reconfigure(self, config: FallDetectionConfig) -> None:
        """Load replacement models only after the single worker releases the old ones."""
        with self._condition:
            for camera in list(self._frames):
                self.reset(camera)
            self._config = config
            self._failed = False
            self._condition.notify()

    def release_models(self) -> None:
        """Unload idle models without waiting on an in-flight inference call."""
        self.reconfigure(self._config.model_copy())

    def expire(self, camera: str, track_id: str) -> None:
        """Request expiry without competing for space in the pixel queue."""
        with self._condition:
            key = TrackKey("live", camera, track_id)
            self._pending.pop(key, None)
            self._tracks.pop(key, None)
            self._condition.notify()

    def submit_frame(
        self,
        camera: str,
        frame_time: float,
        objects: Sequence[dict[str, Any]],
        frame: np.ndarray | None,
        policy: CameraFallDetectionConfig,
        still_current: Callable[[], bool],
    ) -> None:
        """Sample a frame publication once, without retaining shared-memory views."""
        if not policy.enabled or not math.isfinite(frame_time):
            return
        now = self._clock()
        lag = self._wall() - frame_time
        with self._condition:
            previous = self._frames.get(camera)
            if previous is not None and frame_time <= previous:
                # A substantial wall-clock rollback starts a new source session;
                # small out-of-order or duplicate publications cannot add evidence.
                if (
                    previous - frame_time > policy.max_lag_s
                    and abs(lag) <= policy.max_lag_s
                ):
                    self.reset(camera)
                else:
                    return
            self._frames[camera] = frame_time
        crops_left = MAX_PENDING
        # Detect resolution can change during a stream refresh. Never interpret
        # a non-I420 slot or odd-size planes as a valid crop.
        if frame is not None and (
            frame.ndim != 2
            or frame.dtype != np.uint8
            or frame.shape[0] % 3
            or frame.shape[1] % 2
        ):
            frame = None
        people = [
            o
            for o in objects
            if o.get("camera") == camera and o.get("label") == "person"
        ]
        if len(people) > MAX_TRACKS:
            # Don't perform quadratic association checks in an overcrowded frame.
            with self._condition:
                stats = self._status(camera)
                stats["seen"] += len(people)
                stats["dropped"] += len(people)
            return
        if len(people) > MAX_PENDING:
            # Prioritize people who have waited longest, including unseen tracks.
            with self._condition:
                last = {
                    key.track_id: track.last_time
                    for key, track in self._tracks.items()
                    if key.source_id == camera
                }
            people.sort(key=lambda o: last.get(o["id"], -math.inf))
        for obj in people:
            if obj.get("false_positive") is not False or not obj.get("id"):
                continue
            key = TrackKey("live", camera, obj["id"])
            if obj.get("end_time") is not None or (
                policy.required_zones
                and not set(policy.required_zones).intersection(
                    obj.get("current_zones", ())
                )
            ):
                self.expire(camera, key.track_id)
                continue
            if obj.get("frame_time") != frame_time or obj["area"] < policy.min_area:
                continue
            with self._condition:
                track = self._tracks.get(key)
                if (
                    track
                    and frame_time - track.last_time + 1e-6 < 1 / policy.sample_fps
                ):
                    continue
                stats = self._status(camera)
                stats["seen"] += 1
                if self._failed:
                    stats["classifiers"] = {
                        "possible_fall": "unavailable",
                        "possible_slip": "unavailable",
                    }
                if (
                    frame is None
                    or abs(lag) > policy.max_lag_s
                    or self._failed
                    or not crops_left
                    or (track is None and len(self._tracks) >= MAX_TRACKS)
                    or (key not in self._pending and len(self._pending) >= MAX_PENDING)
                ):
                    stats["dropped"] += 1
                    continue
            height, width = frame.shape[0] * 2 // 3, frame.shape[1]
            x1, y1, x2, y2 = map(int, obj["box"])
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                with self._condition:
                    stats["dropped"] += 1
                continue
            region = _region(height, width, (x1, y1, x2, y2))
            if any(
                other["id"] != key.track_id
                and other.get("frame_time") == frame_time
                and other.get("end_time") is None
                and self._intersects(region, other["box"])
                for other in people
            ):
                # A single-person pose model cannot disambiguate another person
                # inside its crop. Even an out-of-zone neighbour can contaminate it.
                with self._condition:
                    stats["dropped"] += 1
                continue
            crops_left -= 1
            crop, affine = _crop(frame, region)
            sample = TrackSample(
                source_kind="live",
                source_id=camera,
                track_id=key.track_id,
                source_time_s=frame_time,
                box_xyxy_px=(x1, y1, x2, y2),
                crop_to_frame_transform=affine,
                crop=crop,
            )
            with self._condition:
                if not still_current():
                    stats["dropped"] += 1
                    continue
                if track is None:
                    track = self._tracks[key] = _Track(
                        frame_time, now, policy.shadow_mode
                    )
                track.last_time, track.last_seen = frame_time, now
                if key in self._pending:
                    stats["dropped"] += 1
                self._pending[key] = _Work(
                    sample, track, now + policy.max_lag_s - max(0, lag)
                )
                self._condition.notify()

    @staticmethod
    def _intersects(a: tuple[int, int, int, int], b: Sequence[int]) -> bool:
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    def drain(self) -> list[ActivityIncident]:
        """Deliver worker results and reap abandoned tracks even when frames stop."""
        with self._condition:
            for key, track in list(self._tracks.items()):
                if self._clock() - track.last_seen > max(5, self._config.history_s):
                    self.expire(key.source_id, key.track_id)
            results = []
            for track, incident in self._results:
                track.delivered.add(incident.incident_id)
                results.append(incident)
            self._results.clear()
            self._condition.notify()
            return results

    def _record(
        self,
        result: ObservationResult,
        key: TrackKey,
        track: _Track,
        finishing: bool = False,
    ) -> None:
        for incident in result.incidents:
            if (incident.source_kind, incident.source_id, incident.track_id) != key:
                continue
            previous = track.published.get(incident.incident_id)
            if previous is None:
                if (
                    len(track.published) >= MAX_RESULTS
                    or finishing
                    or incident.status == "ended_unobserved"
                ):
                    continue
            elif previous.status != "active" or incident.status == previous.status:
                continue
            if track.shadow:
                logger.info(
                    "Shadow activity %s %s on %s",
                    incident.action,
                    incident.status,
                    key.source_id,
                )
            else:
                self._condition.wait_for(
                    lambda: (
                        self._stopped
                        or len(self._results) < MAX_RESULTS
                        or (not finishing and self._tracks.get(key) is not track)
                    )
                )
                if self._stopped or (
                    not finishing and self._tracks.get(key) is not track
                ):
                    return
                if finishing and incident.incident_id not in track.published:
                    continue
                self._results.append((track, incident))
            track.published[incident.incident_id] = incident

    def _close_unobserved(self, key: TrackKey, track: _Track) -> None:
        # The engine may have advanced before a result timed out or failed.
        # Close only known active incidents; never infer a recovery time.
        final = tuple(
            replace(i, status="ended_unobserved", end_s=None)
            for i in track.published.values()
            if i.status == "active"
        )
        self._record(
            ObservationResult(assessments=(), incidents=final),
            key,
            track,
            finishing=True,
        )

    def _run(self) -> None:
        engine: ActivityEngine | None = None
        config: FallDetectionConfig | None = None
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: (
                        self._stopped
                        or self._pending
                        or self._reset
                        or config is not self._config
                        or any(
                            self._tracks.get(k) is not t for k, t in self._owned.items()
                        )
                    )
                )
                if self._stopped:
                    break
                expired = [
                    (k, t)
                    for k, t in self._owned.items()
                    if self._tracks.get(k) is not t
                ]
                for key, _ in expired:
                    self._owned.pop(key)
                resets, self._reset = self._reset, set()
                next_config = self._config
                work = self._pending.popitem(last=False)[1] if self._pending else None
                if work:
                    self._owned[work.sample.key] = work.track
            try:
                if engine:
                    for key, track in expired:
                        final = engine.end_track(key)
                        with self._condition:
                            self._record(final, key, track, finishing=True)
                            self._close_unobserved(key, track)
                    for camera in resets:
                        engine.reset(SourceKey("live", camera))
                if next_config is not config:
                    config, engine = next_config, None
                if not work:
                    continue
                key = work.sample.key
                if engine is None:
                    engine = self._factory(next_config)
                if self._clock() > work.deadline:
                    with self._condition:
                        if self._tracks.get(key) is work.track:
                            self._status(key.source_id)["dropped"] += 1
                    continue
                result = engine.observe(work.sample)
                with self._condition:
                    if self._tracks.get(key) is not work.track:
                        continue
                    stats = self._status(key.source_id)
                    if self._clock() > work.deadline:
                        stats["dropped"] += 1
                        # Inference may have advanced state; never use a stale
                        # decision as evidence for a future fresh observation.
                        self.expire(key.source_id, key.track_id)
                        continue
                    stats["analyzed"] += 1
                    stats["classifiers"] = {
                        a.action: a.verdict for a in result.assessments
                    }
                    self._record(result, key, work.track)
            except Exception:
                logger.exception("Activity engine unavailable until reconfigured")
                with self._condition:
                    for key, track in [*expired, *self._owned.items()]:
                        self._close_unobserved(key, track)
                    if self._config is next_config:
                        self._failed = True
                        for queued in self._pending.values():
                            self._status(queued.sample.source_id)["dropped"] += 1
                        if work and self._tracks.get(work.sample.key) is work.track:
                            self._status(work.sample.source_id)["dropped"] += 1
                        for stats in self._stats.values():
                            stats["classifiers"] = {
                                "possible_fall": "unavailable",
                                "possible_slip": "unavailable",
                            }
                        self._pending.clear()
                    self._owned.clear()
                engine = None
            finally:
                # The loop may sleep indefinitely before the next frame.
                del work

    def shutdown(self) -> None:
        """Invalidate outstanding work; an unresponsive model cannot block shutdown."""
        with self._condition:
            self._stopped = True
            self._pending.clear()
            self._tracks.clear()
            self._condition.notify_all()
        self._worker.join(timeout=1)
