"""Health rule integration with synthetic clocks and trusted status messages."""

from pathlib import Path
from threading import Event
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from frigate.alert_rules.engine import AlertRules
from frigate.alert_rules.health import HEARTBEAT_TTL
from frigate.alert_rules.store import Rule, RuleStore
from frigate.api.alert_rules import router
from frigate.config.camera.record import RecordConfig


class TestHealthRules(TestCase):
    def setUp(self):
        self.store = RuleStore(Path(":memory:"))
        self.addCleanup(self.store.db.close)
        self.send = Mock(return_value={"push": "queued"})
        self.visual = Mock(return_value=None)
        self.fps = Mock(return_value=1.0)
        self.engine = AlertRules(
            self.store,
            Event(),
            Mock(),
            lambda: ["front", "back"],
            lambda _: True,
            self.send,
            visual_sample=self.visual,
            capture_fps=self.fps,
        )

    def save(self, kind, **fields):
        return self.store.save(
            Rule(
                name=kind,
                rule_type=kind,
                enabled=True,
                notification_channels=["push"],
                cooldown_seconds=0,
                **fields,
            )
        )

    def signal(self, stamp, status, cam="front", source="watchdog", stream="detect"):
        with patch("frigate.alert_rules.engine.time.monotonic", return_value=stamp):
            self.engine.enqueue_health(cam, source, stream, status)
        if not self.engine.queue.empty():
            _, event, _ = self.engine.queue.get_nowait()
            self.engine.observe_health(event, stamp, stamp, stamp)

    def test_restoration_requires_real_outage_and_continuity(self):
        key = self.save("camera_restored")
        for i, status in enumerate(
            ("online", "disabled", "online", "online", "offline", "offline")
        ):
            self.signal(i, status)
        self.signal(6, "online", cam="back")
        self.send.assert_not_called()
        self.signal(7, "online")
        self.signal(8, "online")
        self.signal(9, "offline")
        self.signal(10 + HEARTBEAT_TTL, "online")
        self.signal(11 + HEARTBEAT_TTL, "offline")
        self.store.save(self.store.rules[key].model_copy(), key)
        self.signal(12 + HEARTBEAT_TTL, "online")
        self.send.assert_called_once_with(self.store.rules[key], "front")

    def test_disconnect_window_counts_edges_not_retries(self):
        self.save("connection_instability", disconnect_count=2, window_seconds=10)
        for stamp, status in [
            (1, "online"),
            (2, "offline"),
            (3, "offline"),
            (4, "online"),
            (6, "offline"),
            (7, "online"),
            (8, "offline"),
            (10, "online"),
            (17, "offline"),
            (18, "online"),
            (29, "offline"),
            (30, "online"),
            (31, "offline"),
        ]:
            self.signal(stamp, status)
        # Cross at 6, 17 (6 has expired), and 31 (17 has expired).
        self.assertEqual(
            sorted(h["time"] for h in self.store.listing()["history"]), [6, 17, 31]
        )

    def test_record_failure_scopes_source_and_stream_and_ignores_public_messages(self):
        self.save("recording_failure")
        self.engine.publish("front/status/record", "offline")
        self.assertTrue(self.engine.queue.empty())
        for t, src, stream, status in [
            (1, "storage", "main", "offline"),
            (2, "watchdog", "main", "online"),
            (3, "storage", "main", "offline"),
            (4, "watchdog", "main", "offline"),
            (5, "storage", "main", "online"),
            (6, "watchdog", "main", "offline"),
            (7, "watchdog", "sub", "offline"),
            (8, "watchdog", "main", "online"),
            (9, "storage", "main", "offline"),
            (10, "watchdog", "sub", "disabled"),
            (11, "watchdog", "sub", "offline"),
        ]:
            self.signal(t, status, source=src, stream=stream)
        self.assertEqual(
            sorted(h["time"] for h in self.store.listing()["history"]), [1, 7, 9, 11]
        )

    def test_low_capture_fps_needs_online_and_sustained_nonzero_samples(self):
        self.save("low_frame_rate", duration_seconds=4, minimum_fps=2)
        for t, value in enumerate([1, 1, 0, None, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]):
            if t in (2, 8):
                self.signal(t, "online")
            if t == 11:
                self.signal(t, "offline")
            self.fps.return_value = value
            self.engine._tick_health(t, t)
        self.assertEqual([h["time"] for h in self.store.listing()["history"]], [9])
        self.visual.assert_not_called()

    def test_visual_processing_shared_and_only_when_eligible(self):
        for kind in ("stream_frozen", "camera_obstructed", "camera_moved"):
            self.save(kind, duration_seconds=2, camera="front")
        with patch("frigate.alert_rules.health.VisualHealthTracker") as tracker:
            tracker.return_value.update.return_value = NS(
                stream_frozen=True, camera_obstructed=True, camera_moved=True
            )
            self.engine._tick_health(0, 0)
            self.visual.assert_not_called()
            self.signal(1, "online")
            for t in (1, 2, 3, 4):
                self.engine._tick_health(t, t)
            self.assertEqual(self.visual.call_count, 4)
            self.assertEqual(self.send.call_count, 3)
            self.engine.permitted = lambda _: False
            self.engine._tick_health(5, 5)
            self.assertFalse(self.engine.health.scenes)
            self.assertEqual(self.visual.call_count, 4)

    def test_api_settings_and_eligibility(self):
        app = FastAPI()
        app.include_router(router)
        camera = NS(
            enabled=True,
            detect=NS(fps=5),
            onvif=NS(host="", autotracking=NS(enabled=False)),
            record=RecordConfig(),
            ffmpeg=NS(inputs=[]),
        )
        app.frigate_config = NS(
            proxy=NS(separator=","),
            auth=NS(roles={"admin": []}),
            cameras={"front": camera},
        )
        base = dict(name="health", enabled=True, notification_channels=["push"])
        with TestClient(app, headers={"remote-role": "admin"}) as client:

            def check(kind, status, **fields):
                result = client.post(
                    "/alert-rules/validate", json=base | {"rule_type": kind} | fields
                )
                self.assertEqual(
                    result.status_code, status, (kind, fields, result.text)
                )
                return result.json()

            self.assertEqual(
                check("connection_instability", 200)["disconnect_count"], 3
            )
            check("connection_instability", 422, window_seconds=0)
            check("connection_instability", 422, disconnect_count=1)
            check("low_frame_rate", 422, minimum_fps=6)
            check("low_frame_rate", 200, minimum_fps=0.5)
            check("low_frame_rate", 422, minimum_fps=0)
            check("camera_restored", 422, duration_seconds=5)
            check("camera_offline", 200, duration_seconds=7200)
            check("camera_restored", 422, disconnect_count=3)
            check("recording_failure", 422)
            check("recording_failure", 200, enabled=False)
            camera.record.enabled = True
            camera.ffmpeg.inputs = [NS(roles=["record"])]
            check("recording_failure", 200)
            for kind in ("camera_obstructed", "camera_moved"):
                camera.onvif.host = ""
                check(kind, 200)
                camera.onvif.host = "ptz"
                check(kind, 422)
            check("stream_frozen", 200)
