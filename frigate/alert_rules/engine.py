"""Event-driven and clock-driven evaluation outside the video processing thread."""

import json
import logging
import math
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from multiprocessing.synchronize import Event
from typing import Any

from frigate.alert_rules.audio import MAX_CHUNK_AGE, AudioChunk, LoudRun
from frigate.alert_rules.health import HEARTBEAT_TTL, CameraHealth, HealthSignal
from frigate.alert_rules.store import (
    AUDIO_LABELS,
    AUDIO_RULES,
    ENVIRONMENT_LABELS,
    OBJECT_RULES,
    TIMED,
    Rule,
    RuleStore,
    RuleType,
)
from frigate.alert_rules.visual_health import VisualSample
from frigate.alert_rules.zones import ZoneMatch
from frigate.comms.base_communicator import Communicator
from frigate.const import ALERT_FRAME_MAX_AGE
from frigate.data_processing.common.fall_detection.live_classifier import (
    LIVE_FALL_VERSION,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraSample:
    online: bool
    motion_available: bool
    moving: bool
    quiet_interval: tuple[float, float] | None = None

    def timer_window(
        self, kind: RuleType, since: float, now: float
    ) -> tuple[float, float] | None:
        """Bound an eligible rule's timer by the available observations."""
        if not self.online or not self.motion_available or self.moving:
            return None
        if kind == "no_motion":
            return since, now
        if kind == "extended_inactivity" and self.quiet_interval is not None:
            start, end = self.quiet_interval
            return max(since, start), end
        return None


def object_key(rule: Rule, event: dict) -> str | None:
    """Identify a qualifying observation, not every update of the same object."""
    before, after = event["before"], event["after"]
    if event["type"] not in {"new", "update"} or after.get("false_positive", True):
        return None
    if (
        rule.object_type not in {"any", after["label"]}
        or after["score"] < rule.minimum_confidence
    ):
        return None
    hazard_labels = ENVIRONMENT_LABELS.get(rule.rule_type)
    if hazard_labels and after["label"].casefold() not in hazard_labels:
        return None
    zones = set(after["current_zones"])
    if rule.rule_type == "object_detected" or hazard_labels:
        return (
            str(after["id"])
            if rule.zone == "entire_frame" or rule.zone in zones
            else None
        )
    previous = set(before["current_zones"]) if event["type"] != "new" else set()
    transition = (
        zones - previous if rule.rule_type == "zone_enter" else previous - zones
    )
    return f"{after['id']}:{after['frame_time']}" if rule.zone in transition else None


def active_fall(payload: Any) -> tuple[str, str] | None:
    """Extract the owner and deduplication key of a v1 live classifier onset."""
    try:
        update = json.loads(payload)
    except (TypeError, ValueError):
        return None
    if not isinstance(update, dict) or update.get("type") != "activity":
        return None
    camera, track = update.get("camera"), update.get("id")
    incident = update.get("incident")
    if (
        not isinstance(incident, dict)
        or not isinstance(camera, str)
        or not camera
        or not isinstance(track, str)
        or not track
        or type(incident.get("schema_version")) is not int
        or incident["schema_version"] != 1
        or incident.get("source_kind") != "live"
        or incident.get("source_id") != camera
        or incident.get("track_id") != track
        or incident.get("action") != "possible_fall"
        or incident.get("status") != "active"
        or incident.get("end_s") is not None
        or incident.get("model_version") != LIVE_FALL_VERSION
    ):
        return None
    token = incident.get("incident_id")
    onset, decision, score = (
        incident.get(k) for k in ("onset_s", "decision_s", "evidence_score")
    )
    if (
        not isinstance(token, str)
        or not token.strip()
        or not all(type(v) in (float, int) for v in (onset, decision, score))
        or not 0 <= onset <= decision < math.inf
        or not 0 <= score <= 1
        or update.get("timestamp") != decision
    ):
        return None
    return camera, token


class AlertRules(Communicator):
    """Consume dispatcher messages and periodically evaluate silent cameras."""

    def __init__(
        self,
        store: RuleStore,
        stop_event: Event,
        sample: Callable[[str], CameraSample | None],
        cameras: Callable[[], list[str]],
        permitted: Callable[[str], bool],
        deliver: Callable[[Rule, str], dict[str, str]],
        detector_ready: Callable[[str], bool] = lambda _: False,
        *,
        capture_fps: Callable[[str], float | None] = lambda _: None,
        visual_sample: Callable[[str, float], VisualSample | None] = lambda *_: None,
        health_supported: Callable[[str, Rule], bool] = lambda *_: True,
    ):
        self.store = store
        self.stop_event = stop_event
        self.sample = sample
        self.cameras = cameras
        self.permitted = permitted
        self.deliver = deliver
        self.detector_ready = detector_ready
        self.health_supported = health_supported
        self.health = CameraHealth(capture_fps, visual_sample, self._fire_health)
        self.queue: queue.Queue = queue.Queue(maxsize=1024)
        self.thread = threading.Thread(
            target=self._run, name="alert_rules", daemon=True
        )
        self.checkpoint = 0.0
        self.monitor_after = 0.0
        self.last_drop_warning = float("-inf")
        self.loud_runs: dict[tuple[str, str], LoudRun] = {}

    def start(self) -> None:
        """Allow capture processes to start before treating zero FPS as an outage."""
        self.monitor_after = time.time() + 30
        self.thread.start()

    def stop(self) -> None:
        self.thread.join(timeout=5)

    def subscribe(self, receiver: Callable) -> None:
        pass

    def publish(self, topic: str, payload: Any, retain: bool = False) -> None:
        if not self.store.rules or not (
            topic in ("events", "tracked_object_update") or topic.endswith("/motion")
        ):
            return
        self._enqueue(topic, payload)

    def enqueue_audio(
        self, camera: str, data: dict, events: tuple[tuple[str, float, str], ...]
    ) -> None:
        """Queue only complete chunks from the internal audio activity handler."""
        sequence, rms, stamp = (data.get(k) for k in ("sequence", "rms", "observed_at"))
        if (
            type(sequence) is int
            and type(rms) in (int, float)
            and 0 <= rms <= 32768
            and type(stamp) in (int, float)
            and math.isfinite(stamp)
        ):
            self._enqueue(
                "audio_chunk", AudioChunk(camera, stamp, sequence, rms, events)
            )

    def _enqueue(self, topic: str, payload: Any) -> None:
        try:
            self.queue.put_nowait((topic, payload, time.time()))
        except queue.Full:
            if time.monotonic() - self.last_drop_warning >= 30:
                logger.warning("Alert rule input queue full; dropping observation")
                self.last_drop_warning = time.monotonic()

    def enqueue_health(
        self, camera: str, source: str, stream: str, status: str
    ) -> None:
        """Accept capture/record observations from the private IPC receiver only."""
        if source not in {"watchdog", "storage"} or status not in {
            "online",
            "offline",
            "disabled",
        }:
            return
        if stream not in {"detect", "main", "sub"} or (
            source == "storage" and stream == "detect"
        ):
            return
        rules = tuple(
            (k, r)
            for k, r in self.store.health_rules
            if r.camera in ("all", camera)
            and (stream != "detect") == (r.rule_type == "recording_failure")
        )
        if rules:
            self._enqueue(
                "health",
                HealthSignal(camera, source, stream, status, time.monotonic(), rules),
            )

    def observe_health(
        self, event: HealthSignal, stamp: float, now: float, mono: float
    ) -> None:
        """Discard queued observations if stale or if the target rule was edited."""
        if now < self.monitor_after or not 0 <= mono - event.mono < HEARTBEAT_TTL:
            return
        for key, rule in event.rules:
            if self.store.rules.get(key) is not rule:
                continue
            if not (
                self.permitted(event.camera)
                and self.health_supported(event.camera, rule)
                and self._scheduled(rule, stamp)
                and self._scheduled(rule, now)
            ):
                self.health.incidents.pop((key, event.camera), None)
                continue
            self.health.signal(key, rule, event, now)

    def _fire_health(
        self, key: str, rule: Rule, camera: str, now: float, token: str
    ) -> bool:
        with self.store.transaction():
            if (
                self.store.rules.get(key) is rule
                and self.permitted(camera)
                and self.health_supported(camera, rule)
                and self._scheduled(rule, now)
            ):
                return self._fire(key, rule, camera, now, token)
        return False

    def _tick_health(self, now: float, mono: float) -> None:
        health_rules = self.store.health_rules
        if not health_rules and not self.health.incidents and not self.health.scenes:
            return
        active = {}
        for camera in self.cameras():
            if not self.permitted(camera):
                continue
            rules = [
                (key, rule)
                for key, rule in health_rules
                if rule.camera in ("all", camera)
                and self.health_supported(camera, rule)
                and self._scheduled(rule, now)
            ]
            if rules:
                active[camera] = rules
        self.health.poll(active, now, mono)

    def enqueue_zone_match(self, match: ZoneMatch) -> None:
        """Deliver outside the tracker thread, never through an external topic."""
        self._enqueue("zone_match", match)

    def observe_zone_match(self, match: ZoneMatch, now: float) -> None:
        """Discard stale, suspended or superseded notifications."""
        if not (
            0 <= now - match.stamp < ALERT_FRAME_MAX_AGE
            and self.permitted(match.camera)
            and self._scheduled(match.rule, match.stamp)
            and self._scheduled(match.rule, now)
        ):
            return
        with self.store.transaction():
            if self.store.rules.get(match.key) is match.rule:
                self._fire(match.key, match.rule, match.camera, now, match.token)

    def _run(self) -> None:
        deadline = time.monotonic()
        while not self.stop_event.is_set():
            try:
                if time.monotonic() >= deadline:
                    deadline = time.monotonic() + 2
                    self.tick(time.time())
                try:
                    topic, payload, stamp = self.queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                if isinstance(payload, HealthSignal):
                    self.observe_health(payload, stamp, time.time(), time.monotonic())
                elif isinstance(payload, ZoneMatch):
                    self.observe_zone_match(payload, time.time())
                elif isinstance(payload, AudioChunk):
                    self.observe_audio(payload, time.time())
                else:
                    self.observe(topic, payload, stamp)
            except Exception:
                logger.exception("Unable to evaluate alert rules")

    @staticmethod
    def _scheduled(rule: Rule, now: float) -> bool:
        if rule.schedule == "always":
            return True
        return (datetime.fromtimestamp(now).weekday() < 5) == (
            rule.schedule == "weekdays"
        )

    def observe_audio(self, chunk: AudioChunk, now: float) -> None:
        """Evaluate fresh levels and confirmed audio events, never cached meter values."""
        if not 0 <= now - chunk.stamp <= MAX_CHUNK_AGE:
            return
        camera = chunk.camera
        permitted = self.permitted(camera)
        with self.store.transaction():
            for key, rule in self.store.rules.items():
                if (
                    not rule.enabled
                    or rule.rule_type not in AUDIO_RULES
                    or rule.camera not in {"all", camera}
                ):
                    continue
                owner = (key, camera)
                if (
                    not permitted
                    or not self._scheduled(rule, chunk.stamp)
                    or not self._scheduled(rule, now)
                ):
                    self.loud_runs.pop(owner, None)
                    continue
                labels = AUDIO_LABELS.get(rule.rule_type)
                if labels is not None:
                    # Parent and child labels (e.g. alarm and fire_alarm) can
                    # describe the same sound. Pick a stable ID regardless of
                    # score ordering so one chunk does not send two alerts.
                    token = min(
                        (
                            event_id
                            for label, score, event_id in chunk.events
                            if label in labels and rule.minimum_confidence <= score <= 1
                        ),
                        default=None,
                    )
                    if token is not None:
                        self._fire(key, rule, camera, now, token)
                    continue
                threshold = rule.audio_threshold_rms
                if threshold is None or chunk.rms <= threshold:
                    self.loud_runs.pop(owner, None)
                    continue
                run = self.loud_runs.get(owner)
                if run is not None and chunk.stamp <= run.last.stamp:
                    continue
                if run is None or not run.continues(rule, chunk):
                    run = self.loud_runs[owner] = LoudRun(rule, chunk, chunk)
                run.last = chunk
                if run.duration() < rule.duration_seconds or (
                    run.notified and not rule.repeat_while_active
                ):
                    continue
                token = str(
                    chunk.sequence if rule.repeat_while_active else run.first.sequence
                )
                sent = self._fire(key, rule, camera, now, token)
                # R71 is a crossing, not a delayed reminder when cooldown ends.
                run.notified = sent or rule.rule_type == "loud_noise"

    def observe(self, topic: str, payload: Any, now: float) -> None:
        event = None
        fall_key = None
        if topic == "tracked_object_update":
            fall = active_fall(payload)
            if fall is None:
                return
            camera, fall_key = fall
        elif topic == "events":
            event = json.loads(payload)
            camera = event["after"]["camera"]
        elif topic.endswith("/motion"):
            camera = topic.split("/")[0]
        else:
            return
        if not self.permitted(camera):
            return
        with self.store.transaction() as db:
            for key, rule in self.store.rules.items():
                if (
                    not rule.enabled
                    or rule.camera not in {"all", camera}
                    or not self._scheduled(rule, now)
                ):
                    continue
                token = None
                if rule.rule_type == "possible_fall":
                    token = fall_key
                elif event and rule.rule_type in OBJECT_RULES:
                    token = object_key(rule, event)
                elif topic.endswith("/motion") and payload == "ON":
                    if rule.rule_type == "no_motion":
                        db.execute(
                            "UPDATE state SET since=NULL,fired=0 WHERE rule=? AND camera=?",
                            (key, camera),
                        )
                    elif rule.rule_type == "motion":
                        token = str(now)
                if token:
                    self._fire(key, rule, camera, now, token)

    def tick(self, now: float) -> None:
        """Evaluate timers even when no camera emits an event."""
        for owner, run in list(self.loud_runs.items()):
            if now - run.last.stamp > MAX_CHUNK_AGE:
                del self.loud_runs[owner]
        if now < self.monitor_after:
            return
        self._tick_health(now, time.monotonic())
        with self.store.transaction() as db:
            if self.monitor_after:
                previous = db.execute("SELECT stamp FROM clock WHERE id=1").fetchone()
                if previous:
                    db.execute(
                        "UPDATE state SET since=since+? WHERE since IS NOT NULL",
                        (max(0, now - previous[0]),),
                    )
                self.monitor_after = 0
            rules = [
                (k, r)
                for k, r in self.store.rules.items()
                if r.enabled
                and r.rule_type in TIMED
                and r.rule_type != "camera_offline"
            ]
            if not rules:
                return
            if now - self.checkpoint >= 15:
                db.execute("INSERT OR REPLACE INTO clock VALUES(1,?)", (now,))
                self.checkpoint = now
            targets = self.cameras()
            for camera in targets:
                applicable = [(k, r) for k, r in rules if r.camera in {"all", camera}]
                if not applicable:
                    continue
                sample = self.sample(camera) if self.permitted(camera) else None
                for key, rule in applicable:
                    state = db.execute(
                        "SELECT * FROM state WHERE rule=? AND camera=?", (key, camera)
                    ).fetchone()
                    since = state["since"] if state else None
                    window = (
                        sample.timer_window(
                            rule.rule_type, since if since is not None else now, now
                        )
                        if sample is not None and self._scheduled(rule, now)
                        else None
                    )
                    if window is None:
                        if since is not None:
                            db.execute(
                                "UPDATE state SET since=NULL,fired=0 WHERE rule=? AND camera=?",
                                (key, camera),
                            )
                        continue
                    start, end = window
                    if since != start:
                        db.execute(
                            "INSERT INTO state(rule,camera,since) VALUES(?,?,?) ON CONFLICT(rule,camera) DO UPDATE SET since=excluded.since,fired=0",
                            (key, camera, start),
                        )
                    if end - start >= rule.duration_seconds and (
                        since != start or not state["fired"] or rule.repeat_while_active
                    ):
                        self._fire(key, rule, camera, now, str(now))

    def _fire(self, key: str, rule: Rule, camera: str, now: float, token: str) -> bool:
        db = self.store.db
        last = db.execute(
            "SELECT last_sent FROM state WHERE rule=? AND camera=?", (key, camera)
        ).fetchone()
        if last and last[0] is not None and now - last[0] < rule.cooldown_seconds:
            return False
        if db.execute(
            "SELECT 1 FROM history WHERE rule=? AND camera=? AND event_key=?",
            (key, camera, token),
        ).fetchone():
            return False
        result = self.deliver(rule, camera)
        self.store.record(key, rule, camera, now, token, result)
        db.execute(
            "INSERT INTO state(rule,camera,fired,last_sent) VALUES(?,?,1,?) ON CONFLICT(rule,camera) DO UPDATE SET fired=1,last_sent=excluded.last_sent",
            (key, camera, now),
        )
        return True
