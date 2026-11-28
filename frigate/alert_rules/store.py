"""Rule definitions and persistent per-camera evaluation state."""

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

RuleType = Literal[
    "no_motion",
    "motion",
    "object_detected",
    "zone_enter",
    "zone_exit",
    "smoke_detected",
    "fire_detected",
    "camera_offline",
]
TIMED = {"no_motion", "camera_offline"}
ENVIRONMENT_LABELS = {
    "smoke_detected": {"smoke"},
    "fire_detected": {"fire", "flame", "flames"},
}
OBJECT_RULES = {"object_detected", "zone_enter", "zone_exit", *ENVIRONMENT_LABELS}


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
    duration_seconds: int = Field(default=0, ge=0, le=2592000)
    minimum_confidence: float = Field(default=0, ge=0, le=1)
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
        if self.rule_type in TIMED:
            if not self.duration_seconds or (
                self.repeat_while_active and not self.cooldown_seconds
            ):
                raise ValueError("Duration and repeat interval must be positive")
        elif self.duration_seconds or self.repeat_while_active:
            raise ValueError(
                "This event rule does not use a duration or repeat interval"
            )
        if self.rule_type not in OBJECT_RULES and (
            self.object_type != "any"
            or self.minimum_confidence
            or self.zone != "entire_frame"
        ):
            raise ValueError(
                "Motion and camera health do not provide object or zone data"
            )
        if self.rule_type.startswith("zone_") and self.zone == "entire_frame":
            raise ValueError("Choose a monitoring zone")
        if self.rule_type in ENVIRONMENT_LABELS and self.object_type != "any":
            raise ValueError("This rule type already specifies its detection labels")
        return self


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
        return key

    def delete(self, key: str) -> None:
        with self.transaction() as db:
            if key not in self.rules:
                raise KeyError(key)
            db.execute("DELETE FROM rules WHERE id=?", (key,))
            del self.rules[key]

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
