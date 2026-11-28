"""Event-driven and clock-driven evaluation outside the video processing thread."""

import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from multiprocessing.synchronize import Event
from typing import Any

from frigate.alert_rules.store import (
    ENVIRONMENT_LABELS,
    OBJECT_RULES,
    TIMED,
    Rule,
    RuleStore,
)
from frigate.comms.base_communicator import Communicator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraSample:
    online: bool
    motion_available: bool
    moving: bool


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
    ):
        self.store = store
        self.stop_event = stop_event
        self.sample = sample
        self.cameras = cameras
        self.permitted = permitted
        self.deliver = deliver
        self.queue: queue.Queue = queue.Queue(maxsize=1024)
        self.thread = threading.Thread(
            target=self._run, name="alert_rules", daemon=True
        )
        self.checkpoint = 0.0
        self.monitor_after = 0.0
        self.last_drop_warning = float("-inf")

    def start(self) -> None:
        """Allow capture processes to start before treating zero FPS as an outage."""
        self.monitor_after = time.time() + 30
        self.thread.start()

    def stop(self) -> None:
        self.thread.join(timeout=5)

    def subscribe(self, receiver: Callable) -> None:
        pass

    def publish(self, topic: str, payload: Any, retain: bool = False) -> None:
        if not self.store.rules or not (topic == "events" or topic.endswith("/motion")):
            return
        try:
            self.queue.put_nowait((topic, payload, time.time()))
        except queue.Full:
            if time.monotonic() - self.last_drop_warning >= 30:
                logger.warning("Alert rule input queue full; dropping observation")
                self.last_drop_warning = time.monotonic()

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

    def observe(self, topic: str, payload: Any, now: float) -> None:
        event = json.loads(payload) if topic == "events" else None
        camera = event["after"]["camera"] if event else topic.split("/")[0]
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
                if event and rule.rule_type in OBJECT_RULES:
                    token = object_key(rule, event)
                elif not event and payload == "ON":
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
        if now < self.monitor_after:
            return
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
                if r.enabled and r.rule_type in TIMED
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
                    active = (
                        sample is not None
                        and self._scheduled(rule, now)
                        and (
                            not sample.online
                            if rule.rule_type == "camera_offline"
                            else sample.online
                            and sample.motion_available
                            and not sample.moving
                        )
                    )
                    if not active:
                        if state and state["since"] is not None:
                            db.execute(
                                "UPDATE state SET since=NULL,fired=0 WHERE rule=? AND camera=?",
                                (key, camera),
                            )
                        continue
                    if not state or state["since"] is None:
                        db.execute(
                            "INSERT INTO state(rule,camera,since) VALUES(?,?,?) ON CONFLICT(rule,camera) DO UPDATE SET since=excluded.since,fired=0",
                            (key, camera, now),
                        )
                    elif now - state["since"] >= rule.duration_seconds and (
                        not state["fired"] or rule.repeat_while_active
                    ):
                        self._fire(key, rule, camera, now, str(now))

    def _fire(self, key: str, rule: Rule, camera: str, now: float, token: str) -> None:
        db = self.store.db
        last = db.execute(
            "SELECT last_sent FROM state WHERE rule=? AND camera=?", (key, camera)
        ).fetchone()
        if last and last[0] is not None and now - last[0] < rule.cooldown_seconds:
            return
        if db.execute(
            "SELECT 1 FROM history WHERE rule=? AND camera=? AND event_key=?",
            (key, camera, token),
        ).fetchone():
            return
        result = self.deliver(rule, camera)
        self.store.record(key, rule, camera, now, token, result)
        db.execute(
            "INSERT INTO state(rule,camera,fired,last_sent) VALUES(?,?,1,?) ON CONFLICT(rule,camera) DO UPDATE SET fired=1,last_sent=excluded.last_sent",
            (key, camera, now),
        )
