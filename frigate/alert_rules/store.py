"""Rule definitions and persistent per-camera evaluation state."""

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from frigate.config import CameraConfig

RuleType = Literal[
    "no_motion",
    "motion",
    "object_detected",
    "zone_enter",
    "zone_exit",
    "zone_occupied",
    "zone_vacant",
    "zone_after_hours",
    "possible_fall",
    "smoke_detected",
    "fire_detected",
    "loud_noise",
    "extended_loud_noise",
    "possible_glass_breaking",
    "possible_gunshot",
    "alarm_detected",
    "camera_offline",
    "camera_restored",
    "stream_frozen",
    "camera_obstructed",
    "camera_moved",
    "low_frame_rate",
    "recording_failure",
    "connection_instability",
    "extended_inactivity",
]
TIMED = {"no_motion", "camera_offline", "extended_inactivity"}
VISUAL_HEALTH = {"stream_frozen", "camera_obstructed", "camera_moved"}
HEALTH_DURATIONS = {
    "stream_frozen": 60,
    "camera_obstructed": 15,
    "camera_moved": 15,
    "low_frame_rate": 30,
}
HEALTH_EVENTS = {"camera_restored", "recording_failure", "connection_instability"}
HEALTH_RULES = {"camera_offline", *HEALTH_DURATIONS, *HEALTH_EVENTS}
LEVEL_RULES = {"loud_noise", "extended_loud_noise"}
AUDIO_LABELS = {
    "possible_glass_breaking": {"shatter"},
    "possible_gunshot": {"gunshot", "machine_gun", "fusillade"},
    "alarm_detected": {
        "alarm",
        "alarm_clock",
        "car_alarm",
        "siren",
        "civil_defense_siren",
        "smoke_detector",
        "fire_alarm",
    },
}
AUDIO_RULES = LEVEL_RULES | AUDIO_LABELS.keys()
ENVIRONMENT_LABELS = {
    "smoke_detected": {"smoke"},
    "fire_detected": {"fire", "flame", "flames"},
}
OBJECT_RULES = {"object_detected", "zone_enter", "zone_exit", *ENVIRONMENT_LABELS}
ZONE_FRAME_RULES = {"zone_occupied", "zone_vacant", "zone_after_hours"}


class PermittedHours(BaseModel):
    """Daily half-open wall-clock interval in an explicit time zone."""

    model_config = ConfigDict(extra="forbid")
    start: str = Field(pattern=r"^([01][0-9]|2[0-3]):[0-5][0-9]$")
    end: str = Field(pattern=r"^([01][0-9]|2[0-3]):[0-5][0-9]$")
    timezone: str = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def valid_window(self) -> Self:
        if self.start == self.end:
            raise ValueError("Opening and closing times must differ")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError("Unknown time zone") from error
        return self

    def allows(self, stamp: float) -> bool:
        """Check the local time at entry, including overnight intervals."""
        local = datetime.fromtimestamp(stamp, ZoneInfo(self.timezone)).strftime("%H:%M")
        if self.start < self.end:
            return self.start <= local < self.end
        return local >= self.start or local < self.end


def supports_extended_inactivity(camera: "CameraConfig") -> bool:
    """Both signals must be enabled before their absence can qualify."""
    return (
        camera.enabled
        and camera.motion.enabled
        and camera.detect.enabled
        and "person" in camera.objects.track
    )


def has_audio_input(camera: "CameraConfig") -> bool:
    """Return whether the camera is configured to supply live audio."""
    return (
        camera.enabled
        and camera.audio.enabled
        and any("audio" in source.roles for source in camera.ffmpeg.inputs)
    )


def supports_audio_rule(camera: "CameraConfig", kind: RuleType) -> bool:
    """Require a live audio input and a listened-for class for classifier rules."""
    return has_audio_input(camera) and (
        kind in LEVEL_RULES
        or bool(AUDIO_LABELS[kind].intersection(camera.audio.listen))
    )


class Rule(BaseModel):
    """Shared schema for the editor, API and evaluator."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80, pattern=r"^[^\r\n]+$")
    enabled: bool = False
    rule_type: RuleType
    camera: str = Field(default="all", min_length=1, max_length=128)
    zone: str = Field(default="entire_frame", min_length=1, max_length=128)
    object_type: str = Field(default="any", min_length=1, max_length=128)
    severity: Literal["info", "warning", "critical"] = "warning"
    duration_seconds: int = Field(
        default_factory=lambda data: (
            14400
            if data.get("rule_type") == "extended_inactivity"
            else HEALTH_DURATIONS.get(data.get("rule_type"), 0)
        ),
        ge=0,
        le=2592000,
    )
    minimum_confidence: float = Field(default=0, ge=0, le=1)
    audio_threshold_rms: int | None = Field(default=None, ge=0, lt=32768)
    minimum_fps: float | None = Field(
        default_factory=lambda data: (
            2.0 if data.get("rule_type") == "low_frame_rate" else None
        ),
        gt=0,
        le=240,
        allow_inf_nan=False,
    )
    disconnect_count: int | None = Field(
        default_factory=lambda data: (
            3 if data.get("rule_type") == "connection_instability" else None
        ),
        strict=True,
        ge=2,
        le=1000,
    )
    window_seconds: int | None = Field(
        default_factory=lambda data: (
            600 if data.get("rule_type") == "connection_instability" else None
        ),
        strict=True,
        ge=1,
        le=86400,
    )
    permitted_hours: PermittedHours | None = None
    schedule: Literal["always", "weekdays", "weekends"] = "always"
    cooldown_seconds: int = Field(default=1800, ge=0, le=2592000)
    repeat_while_active: bool = False
    notification_channels: list[Literal["email", "push"]] = Field(
        min_length=1, max_length=2
    )

    @model_validator(mode="after")
    def applicable(self) -> Self:
        if len(set(self.notification_channels)) != len(self.notification_channels):
            raise ValueError("Duplicate channel")
        if (self.rule_type in LEVEL_RULES) != (self.audio_threshold_rms is not None):
            raise ValueError("Only volume rules take a required RMS threshold")
        if (self.rule_type == "low_frame_rate") != (self.minimum_fps is not None):
            raise ValueError("Only low frame rate rules take a minimum capture FPS")
        for value in (self.disconnect_count, self.window_seconds):
            if (self.rule_type == "connection_instability") != (value is not None):
                raise ValueError(
                    "Only connection instability rules take a disconnect count and window"
                )
        if (
            self.rule_type in TIMED
            or self.rule_type in HEALTH_DURATIONS
            or self.rule_type == "extended_loud_noise"
        ):
            if not self.duration_seconds or (
                self.repeat_while_active and not self.cooldown_seconds
            ):
                raise ValueError("Duration and repeat interval must be positive")
        elif self.duration_seconds or self.repeat_while_active:
            raise ValueError(
                "This event rule does not use a duration or repeat interval"
            )
        if (self.rule_type == "zone_after_hours") != (self.permitted_hours is not None):
            raise ValueError("Only after-hours entry requires permitted hours")
        if self.rule_type in ZONE_FRAME_RULES and self.minimum_confidence:
            raise ValueError("Zone membership uses confirmed tracks, not frame scores")
        if self.rule_type not in OBJECT_RULES | ZONE_FRAME_RULES and (
            self.object_type != "any"
            or (self.minimum_confidence and self.rule_type not in AUDIO_LABELS)
            or self.zone != "entire_frame"
        ):
            raise ValueError(
                "This rule type does not support object, confidence, or zone filters"
            )
        if self.rule_type.startswith("zone_") and self.zone == "entire_frame":
            raise ValueError("Choose a monitoring zone")
        if self.rule_type in ENVIRONMENT_LABELS and self.object_type != "any":
            raise ValueError("This rule type already specifies its detection labels")
        return self


def supports_health_rule(camera: "CameraConfig", rule: Rule) -> bool:
    """Check the signal required by this rule, independent of object detection."""
    if not camera.enabled:
        return False
    if rule.rule_type == "low_frame_rate":
        return rule.minimum_fps is not None and rule.minimum_fps <= camera.detect.fps
    if rule.rule_type in {"camera_moved", "camera_obstructed"}:
        return not camera.onvif.host and not camera.onvif.autotracking.enabled
    if rule.rule_type == "recording_failure":
        return any(
            camera.record.stream_enabled(stream)
            and any(role in src.roles for src in camera.ffmpeg.inputs)
            for stream, role in (("main", "record"), ("sub", "record_sub"))
        )
    return True


def supports_zone_rule(camera: "CameraConfig", rule: Rule) -> bool:
    """Require an enabled zone that can observe the requested classification."""
    zone = camera.zones.get(rule.zone)
    if not (camera.enabled and camera.detect.enabled and zone and zone.enabled):
        return False
    tracked = set(camera.objects.track)
    if zone.objects:
        tracked.intersection_update(zone.objects)
    return bool(tracked) if rule.object_type == "any" else rule.object_type in tracked


class RuleStore:
    """Serialize edits and evaluation transactions without a separate DB service."""

    def __init__(self, path: Path):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS rules(id TEXT PRIMARY KEY, definition TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS state(
                rule TEXT REFERENCES rules(id) ON DELETE CASCADE, camera TEXT,
                since REAL, fired INTEGER DEFAULT 0, last_sent REAL,
                PRIMARY KEY(rule,camera));
            CREATE TABLE IF NOT EXISTS history(
                id INTEGER PRIMARY KEY, rule TEXT, name TEXT, camera TEXT,
                time REAL, event_key TEXT, status TEXT, UNIQUE(rule,camera,event_key));
            CREATE TABLE IF NOT EXISTS clock(id INTEGER PRIMARY KEY, stamp REAL);
        """)
        self.rules = {
            row["id"]: Rule.model_validate_json(row["definition"])
            for row in self.db.execute("SELECT * FROM rules")
        }
        self._refresh_targets()

    def _refresh_targets(self) -> None:
        # Immutable snapshot for the audio IPC thread; avoid enqueueing samples
        # from every camera just because an unrelated rule exists.
        self.audio_targets = frozenset(
            r.camera
            for r in self.rules.values()
            if r.enabled and r.rule_type in AUDIO_RULES
        )
        self.health_rules = tuple(
            (key, rule)
            for key, rule in self.rules.items()
            if rule.enabled and rule.rule_type in HEALTH_RULES
        )
        self.zone_rules = tuple(
            (key, rule)
            for key, rule in self.rules.items()
            if rule.enabled and rule.rule_type in ZONE_FRAME_RULES
        )

    @contextmanager
    def transaction(self):
        """Share one writer across API requests and the evaluator thread."""
        with self.lock, self.db:
            yield self.db

    def save(self, rule: Rule, key: str | None = None) -> str:
        with self.transaction() as db:
            if key is not None and key not in self.rules:
                raise KeyError(key)
            key = key or uuid4().hex
            db.execute(
                "INSERT INTO rules VALUES(?,?) ON CONFLICT(id) DO UPDATE SET definition=excluded.definition",
                (key, rule.model_dump_json()),
            )
            db.execute("DELETE FROM state WHERE rule=?", (key,))
            self.rules[key] = rule
            self._refresh_targets()
        return key

    def delete(self, key: str) -> None:
        with self.transaction() as db:
            if key not in self.rules:
                raise KeyError(key)
            db.execute("DELETE FROM rules WHERE id=?", (key,))
            del self.rules[key]
            self._refresh_targets()

    def listing(self) -> dict:
        with self.lock:
            return {
                "rules": [dict(id=k, **r.model_dump()) for k, r in self.rules.items()],
                "history": [
                    dict(dict(row), status=json.loads(row["status"]))
                    for row in self.db.execute(
                        "SELECT name,camera,time,status FROM history ORDER BY id DESC LIMIT 50"
                    )
                ],
            }

    def record(
        self, key: str, rule: Rule, camera: str, now: float, token: str, status: dict
    ) -> None:
        self.db.execute(
            "INSERT INTO history(rule,name,camera,time,event_key,status) VALUES(?,?,?,?,?,?)",
            (key, rule.name, camera, now, token, json.dumps(status)),
        )
        self.db.execute(
            "DELETE FROM history WHERE id <= (SELECT MAX(id)-5000 FROM history)"
        )
