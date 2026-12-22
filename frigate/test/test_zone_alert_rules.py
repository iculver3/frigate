"""Test zone rules using complete synthetic frames and isolated delivery."""

from datetime import datetime
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from frigate.alert_rules.engine import AlertRules
from frigate.alert_rules.store import PermittedHours, Rule, RuleStore
from frigate.alert_rules.zones import ZoneMonitor
from frigate.api.alert_rules import router
from frigate.const import ALERT_FRAME_MAX_AGE
from frigate.track.object_processing import TrackedObjectProcessor


class TestZoneAlerts(TestCase):
    def setUp(self):
        self.camera = SimpleNamespace(
            enabled=True,
            detect=SimpleNamespace(enabled=True),
            zones={"yard": SimpleNamespace(enabled=True, objects=["person"])},
            objects=SimpleNamespace(track=["person", "car"]),
        )
        self.monitors = {c: ZoneMonitor() for c in ("front", "back")}
        self.store = RuleStore(Path(":memory:"))
        self.addCleanup(self.store.db.close)
        self.send = Mock(return_value={"push": "queued"})
        self.engine = AlertRules(
            self.store, Event(), Mock(), Mock(), lambda c: True, self.send
        )
        self.hours = {"start": "08:00", "end": "17:00", "timezone": "UTC"}

    def rule(self, kind, **fields):
        return Rule(
            name=kind,
            rule_type=kind,
            enabled=True,
            notification_channels=["push"],
            zone="yard",
            object_type="person",
            **fields,
        )

    @staticmethod
    def track(key, label="person", tentative=False, ended=None):
        return SimpleNamespace(
            current_zones=["yard"],
            false_positive=tentative,
            obj_data={"id": key, "label": label, "end_time": ended, "stationary": True},
        )

    def frame(self, stamp, *tracks, camera="front"):
        return list(
            self.monitors[camera].observe(
                camera, self.camera, self.store.zone_rules, stamp, tracks
            )
        )

    def test_first_and_last_confirmed_matching_tracks_per_camera(self):
        for kind in ("zone_occupied", "zone_vacant"):
            self.store.save(self.rule(kind))
        a, b = self.track("a"), self.track("b")
        self.assertFalse(
            self.frame(100, self.track("c", "car"), self.track("t", tentative=True))
        )
        self.assertFalse(self.frame(100, b, camera="back"))
        self.assertEqual(
            [m.rule.rule_type for m in self.frame(101, a)], ["zone_occupied"]
        )
        self.assertFalse(self.frame(102, a, b))
        self.assertFalse(self.frame(103, b))
        self.assertFalse(self.frame(104, a))  # replacement
        self.assertFalse(self.frame(104))  # duplicate
        self.assertFalse(self.frame(103))  # out of order
        self.assertEqual(
            [m.rule.rule_type for m in self.frame(105, self.track("a", ended=105))],
            ["zone_vacant"],
        )
        self.assertEqual([m.camera for m in self.frame(101, camera="back")], ["back"])

    def test_recovery_edit_and_delivery_guards(self):
        rule = self.rule("zone_occupied", cooldown_seconds=30)
        key = self.store.save(rule)
        a = self.track("a")
        self.assertFalse(self.frame(100))
        (match,) = self.frame(101, a)
        self.engine.observe_zone_match(match, 101 + ALERT_FRAME_MAX_AGE)
        self.engine.permitted = lambda _: False
        self.engine.observe_zone_match(match, 101)
        self.send.assert_not_called()
        self.engine.permitted = lambda _: True
        self.engine.observe_zone_match(match, 101)
        self.engine.observe_zone_match(match, 101)
        self.frame(102)
        self.engine.observe_zone_match(self.frame(103, a)[0], 103)
        self.send.assert_called_once_with(rule, "front")
        self.frame(104)
        self.assertFalse(self.frame(104 + ALERT_FRAME_MAX_AGE, a))
        self.monitors["front"].reset()
        self.assertFalse(self.frame(200))
        (old,) = self.frame(201, a)
        self.store.save(rule.model_copy(), key)
        self.engine.observe_zone_match(old, 201)
        self.assertFalse(self.frame(202, a))
        self.store.delete(key)
        self.assertFalse(self.store.zone_rules)
        self.send.assert_called_once()

    def test_tracker_callback_does_not_report_recovery_as_a_departure(self):
        self.store.save(self.rule("zone_vacant"))
        processor = Mock(camera_states={}, camera_states_lock=Lock())
        processor.dispatcher.alert_rules = self.engine
        ready = Mock(return_value=True)
        self.engine.detector_ready = ready
        state = Mock(camera_config=self.camera)
        with patch("frigate.track.object_processing.CameraState", return_value=state):
            TrackedObjectProcessor.create_camera_state(processor, "front")
        observe = dict(call.args for call in state.on.call_args_list)["zone_frame"]
        tracks = {"a": self.track("a")}
        with patch("frigate.track.object_processing.time.time") as clock:
            for stamp, members, readable, current, healthy in (
                (100, tracks, True, True, True),
                (101, {}, False, True, True),
                (102, {}, True, True, True),
                (103, tracks, True, True, True),
                (104, {}, True, False, True),
                (105, {}, True, True, True),
                (106, tracks, True, True, True),
                (107, {}, True, True, False),
                (108, {}, True, True, True),
                (109, tracks, True, True, True),
            ):
                clock.return_value = stamp
                ready.return_value = healthy
                processor.frame_manager.frame_is_current.return_value = current
                observe(stamp, members, readable, "front_frame0")
                self.assertTrue(self.engine.queue.empty())
            clock.return_value = 110
            observe(101, {}, False, "front_frame0")
            observe(110, {}, True, "front_frame0")
            _, match, _ = self.engine.queue.get_nowait()
            self.engine.observe_zone_match(match, 110)
            self.send.assert_called_once_with(match.rule, "front")

    def test_lingering_new_entrant_and_reentry_at_closing(self):
        self.store.save(self.rule("zone_after_hours", permitted_hours=self.hours))
        end = 17 * 3600
        a, b = self.track("a"), self.track("b")
        self.assertFalse(self.frame(end - 2))
        self.assertFalse(self.frame(end - 1, a))
        self.assertFalse(self.frame(end, a))
        self.assertEqual(len(self.frame(end + 1, a, b)), 1)
        self.assertFalse(self.frame(end + 2, a))
        self.assertEqual(len(self.frame(end + 3, a, b)), 1)

    def test_local_opening_closing_overnight_and_repeated_hour(self):
        hours = PermittedHours(start="22:00", end="02:00", timezone="America/New_York")
        for utc, allowed in (
            ("2026-11-01T01:59Z", False),
            ("2026-11-01T02:00Z", True),
            ("2026-11-01T05:30Z", True),
            ("2026-11-01T06:30Z", True),
            ("2026-11-01T07:00Z", False),
        ):
            with self.subTest(utc=utc):
                self.assertEqual(
                    hours.allows(datetime.fromisoformat(utc).timestamp()), allowed
                )

    def test_api_checks_zone_target_and_window(self):
        app = FastAPI()
        app.include_router(router)
        app.frigate_config = SimpleNamespace(
            proxy=SimpleNamespace(separator=","),
            auth=SimpleNamespace(roles={"admin": []}),
            cameras={"front": self.camera},
        )
        body = self.rule("zone_after_hours", permitted_hours=self.hours).model_dump()
        with TestClient(app, headers={"remote-role": "admin"}) as client:
            for overrides in (
                {"zone": "entire_frame"},
                {"zone": "missing"},
                {"object_type": "car"},
                {"permitted_hours": None},
                {"minimum_confidence": 0.8},
                {"rule_type": "zone_occupied"},
                *(
                    {"permitted_hours": self.hours | fields}
                    for fields in (
                        {"timezone": "bad/zone"},
                        {"end": "08:00"},
                        {"start": "25:00"},
                    )
                ),
            ):
                with self.subTest(overrides=overrides):
                    self.assertEqual(
                        client.post(
                            "/alert-rules/validate", json=body | overrides
                        ).status_code,
                        422,
                    )
            self.assertEqual(
                client.post("/alert-rules/validate", json=body).status_code, 200
            )
            self.camera.zones["yard"].enabled = False
            self.assertEqual(
                client.post("/alert-rules/validate", json=body).json()["detail"],
                "zone_detection_unavailable",
            )
