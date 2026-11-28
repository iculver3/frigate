"""Evaluate actual rule transitions with synthetic observations and isolated storage."""

import json
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from frigate.alert_rules.engine import AlertRules, CameraSample
from frigate.alert_rules.store import Rule, RuleStore
from frigate.api.alert_rules import router
from frigate.comms.webpush import WebPushClient


class TestAlertRules(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "rules.sqlite"
        self.store = RuleStore(self.path)
        self.addCleanup(self.store.db.close)
        self.sample = Mock(return_value=CameraSample(True, True, False))
        self.send = Mock(return_value={"email": "queued"})
        self.engine = AlertRules(
            self.store,
            threading.Event(),
            self.sample,
            lambda: ["front"],
            lambda c: c == "front",
            self.send,
        )

    def rule(self, kind, **fields):
        return Rule(
            name="Front door",
            enabled=True,
            rule_type=kind,
            notification_channels=["email"],
            **fields,
        )

    def test_inactivity_needs_continuous_healthy_observation(self):
        self.store.save(self.rule("no_motion", duration_seconds=60))
        self.engine.tick(100)
        self.sample.return_value = CameraSample(False, False, False)
        self.engine.tick(160)
        self.sample.return_value = CameraSample(True, False, False)
        self.engine.tick(220)
        self.send.assert_not_called()
        self.sample.return_value = CameraSample(True, True, False)
        self.engine.tick(240)
        self.engine.observe("front/motion", "ON", 295)
        self.engine.tick(300)
        self.engine.tick(359)
        self.send.assert_not_called()
        self.engine.tick(360)
        self.engine.tick(10000)
        self.send.assert_called_once()
        self.assertEqual(
            self.store.listing()["history"][0]["status"], {"email": "queued"}
        )

    def test_warmup_and_downtime_do_not_count_as_observations(self):
        self.store.save(self.rule("no_motion", duration_seconds=60))
        self.engine.tick(100)
        self.engine.tick(130)
        self.engine.monitor_after = 1000
        self.sample.return_value = None
        self.engine.tick(990)
        self.sample.return_value = CameraSample(True, True, False)
        self.engine.tick(1000)
        self.engine.tick(1029)
        self.send.assert_not_called()
        self.engine.tick(1030)
        self.send.assert_called_once()

    def test_offline_recovery_and_repeat(self):
        self.store.save(
            self.rule(
                "camera_offline",
                duration_seconds=10,
                cooldown_seconds=20,
                repeat_while_active=True,
            )
        )
        self.sample.return_value = CameraSample(False, False, False)
        for now in [100, 109, 110, 129, 130]:
            self.engine.tick(now)
        self.assertEqual(self.send.call_count, 2)
        self.sample.return_value = CameraSample(True, True, False)
        self.engine.tick(132)
        self.engine.tick(300)
        self.assertEqual(self.send.call_count, 2)

    def test_zone_transitions_object_confidence_and_no_duplicate(self):
        for kind in ["object_detected", "zone_enter", "zone_exit"]:
            self.store.save(
                self.rule(
                    kind,
                    zone="porch",
                    object_type="person",
                    minimum_confidence=0.8,
                    cooldown_seconds=0,
                )
            )
        before = {"current_zones": []}
        obj = dict(
            camera="front",
            id="track1",
            label="person",
            score=0.79,
            current_zones=["porch"],
            false_positive=False,
            frame_time=100,
        )

        def observe(previous, current):
            self.engine.observe(
                "events",
                json.dumps(dict(type="update", before=previous, after=current)),
                101,
            )

        observe(before, obj)
        self.send.assert_not_called()
        obj["score"] = 0.9
        observe(before, obj)
        observe(before, obj)
        self.assertEqual(self.send.call_count, 2)
        observe(obj, dict(obj, current_zones=[], frame_time=150))
        self.assertEqual(self.send.call_count, 3)

    def test_persisted_rules_pause_and_cooldown(self):
        rule = self.rule("motion", cooldown_seconds=30)
        key = self.store.save(rule)
        self.engine.observe("front/motion", "ON", 100)
        reopened = RuleStore(self.path)
        self.addCleanup(reopened.db.close)
        self.engine.store = reopened
        self.engine.observe("front/motion", "ON", 110)
        self.engine.observe("other/motion", "ON", 150)
        reopened.save(rule.model_copy(update={"enabled": False}), key)
        self.engine.observe("front/motion", "ON", 155)
        self.send.assert_called_once()
        self.assertEqual(len(reopened.listing()["history"]), 1)

    def test_environmental_tracks_filter_and_deduplicate_by_rule(self):
        for kind in ("smoke_detected", "fire_detected"):
            self.store.save(
                self.rule(kind, zone="yard", minimum_confidence=0.8, cooldown_seconds=0)
            )

        def observe(label, event_type="new", **overrides):
            obj = dict(
                camera="front",
                id=label,
                label=label,
                score=0.8,
                current_zones=["yard"],
                false_positive=False,
            )
            self.engine.observe(
                "events",
                json.dumps(
                    {"type": event_type, "before": {}, "after": obj | overrides}
                ),
                100,
            )

        for label in ("fire hydrant", "smoke alarm", "person"):
            observe(label)
        observe("fire", false_positive=True)
        observe("smoke", score=0.79)
        observe("fire", current_zones=[])
        observe("smoke", event_type="end")
        self.engine.observe("front/motion", "ON", 100)
        self.send.assert_not_called()
        for label, kind in [
            ("Smoke", "smoke_detected"),
            ("Fire", "fire_detected"),
            ("flame", "fire_detected"),
            ("FLAMES", "fire_detected"),
        ]:
            observe(label)
            observe(label, event_type="update")
            self.assertEqual(self.send.call_args.args[0].rule_type, kind)
        self.assertEqual(self.send.call_count, 4)
        self.assertEqual(len(self.store.listing()["history"]), 4)

    def test_dispatch_respects_selected_channels_and_camera_access(self):
        notifier = Mock()
        notifier.config.notifications.email = "alerts@example.org"
        notifier.web_pushers = {
            "allowed": [Mock()],
            "restricted": [Mock()],
            "empty": [],
        }
        notifier._user_has_camera_access.side_effect = lambda user, camera: (
            user == "allowed"
        )
        rule = self.rule("motion")
        result = WebPushClient.send_rule_alert(notifier, rule, "front")
        notifier.smtp.enqueue.assert_called_once()
        notifier.send_push_notification.assert_not_called()
        self.assertEqual(result, {"email": "queued"})
        result = WebPushClient.send_rule_alert(
            notifier,
            rule.model_copy(update={"notification_channels": ["push"]}),
            "front",
        )
        notifier.send_push_notification.assert_called_once()
        self.assertEqual(
            notifier.send_push_notification.call_args.kwargs["user"], "allowed"
        )
        self.assertEqual(result, {"push": "queued"})

    def test_api_permissions_and_saved_rule_reaches_evaluator(self):
        app = FastAPI()
        app.include_router(router)
        app.dispatcher = SimpleNamespace(alert_rules=self.engine)
        app.frigate_config = SimpleNamespace(
            proxy=SimpleNamespace(separator=","),
            auth=SimpleNamespace(roles={"admin": [], "viewer": []}),
            cameras={
                "front": SimpleNamespace(
                    zones={}, objects=SimpleNamespace(track=["person"])
                )
            },
        )
        body = self.rule("motion").model_dump()
        with TestClient(app) as client:
            for role in ({}, {"remote-role": "viewer"}):
                for method, path in (
                    ("get", ""),
                    ("post", ""),
                    ("put", "/123"),
                    ("delete", "/123"),
                    ("post", "/validate"),
                ):
                    self.assertEqual(
                        client.request(
                            method, "/alert-rules" + path, headers=role, json=body
                        ).status_code,
                        403,
                    )
            client.headers.update({"remote-role": "admin"})
            self.assertEqual(
                client.post("/alert-rules/validate", json=body).status_code, 200
            )
            self.assertFalse(self.store.rules)
            self.assertEqual(
                client.post(
                    "/alert-rules", json=dict(body, camera="missing")
                ).status_code,
                422,
            )
            res = client.post("/alert-rules", json=body)
            self.assertEqual(res.status_code, 201, res.text)
            self.engine.observe("front/motion", "ON", 100)
            self.assertEqual(
                client.get("/alert-rules").json()["history"][0]["camera"], "front"
            )
            url = "/alert-rules/" + res.json()["id"]
            self.assertEqual(
                client.put(url, json=dict(body, enabled=False)).status_code, 200
            )
            self.assertEqual(client.delete(url).status_code, 200)
            self.assertEqual(client.put(url, json=body).status_code, 404)

    def test_environmental_activation_requires_a_capable_camera_in_the_zone(self):
        app = FastAPI()
        app.include_router(router)
        app.dispatcher = SimpleNamespace(alert_rules=self.engine)
        yard = SimpleNamespace(enabled=True, objects=["person"])
        camera = SimpleNamespace(
            enabled=True,
            detect=SimpleNamespace(enabled=True),
            objects=SimpleNamespace(track=["Smoke", "fire hydrant", "person"]),
            zones={"yard": yard},
        )
        app.frigate_config = SimpleNamespace(
            proxy=SimpleNamespace(separator=","),
            auth=SimpleNamespace(roles={"admin": []}),
            cameras={"front": camera},
        )
        with TestClient(app, headers={"remote-role": "admin"}) as client:
            body = self.rule("smoke_detected", zone="yard").model_dump()
            paused = client.post("/alert-rules", json=dict(body, enabled=False))
            self.assertEqual(paused.status_code, 201, paused.text)
            url = "/alert-rules/" + paused.json()["id"]
            self.assertEqual(client.put(url, json=body).status_code, 422)
            yard.objects = []
            self.assertEqual(client.put(url, json=body).status_code, 200)
            fire = dict(body, rule_type="fire_detected")
            self.assertEqual(
                client.post("/alert-rules/validate", json=fire).status_code, 422
            )
            camera.objects.track.append("Flame")
            self.assertEqual(
                client.post("/alert-rules/validate", json=fire).status_code, 200
            )
            self.assertEqual(
                client.post(
                    "/alert-rules", json=dict(fire, object_type="person")
                ).status_code,
                422,
            )
            camera.detect.enabled = False
            self.assertEqual(client.post("/alert-rules", json=fire).status_code, 422)
