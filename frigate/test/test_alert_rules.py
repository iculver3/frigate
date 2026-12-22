"""Evaluate actual rule transitions with synthetic observations and isolated storage."""

import json
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from frigate.alert_rules.engine import AlertRules, CameraSample
from frigate.alert_rules.store import Rule, RuleStore
from frigate.api.alert_rules import router
from frigate.camera.state import CameraState
from frigate.comms.webpush import WebPushClient
from frigate.config.fall_detection import CameraFallDetectionConfig, FallDetectionConfig
from frigate.data_processing.common.fall_detection.live_classifier import (
    LIVE_FALL_VERSION,
)
from frigate.data_processing.real_time.fall_detection import create_live_engine
from frigate.test.test_activity_pose_fall import FALL, pose, sample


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

    def test_extended_inactivity_uses_observed_time_per_camera(self):
        rule = self.rule("extended_inactivity")
        self.assertEqual(rule.duration_seconds, 14400)
        self.store.save(rule)
        self.engine.cameras = lambda: ["front", "back"]
        self.engine.permitted = lambda _: True

        def tick(now, front, back):
            self.sample.side_effect = lambda c: CameraSample(
                True, True, False, front if c == "front" else back
            )
            self.engine.tick(now)

        tick(100, (1, 100), (1, 100))
        tick(14500, (1, 14499), (14499, 14500))
        self.send.assert_not_called()
        tick(14501, (1, 14500), (14499, 14501))
        self.send.assert_called_once_with(rule, "front")
        # Only the back camera was interrupted between ticks.
        tick(28898, (1, 28898), (14499, 28898))
        self.send.assert_called_once()
        tick(28899, (1, 28899), (14499, 28899))
        self.assertEqual(self.send.call_count, 2)
        self.send.assert_called_with(rule, "back")

    def test_extended_inactivity_resets_on_unavailability_and_honors_repeat(self):
        self.store.save(
            self.rule(
                "extended_inactivity",
                duration_seconds=10,
                repeat_while_active=True,
                cooldown_seconds=20,
            )
        )
        for i, interruption in enumerate(
            (
                CameraSample(True, True, False),  # Unknown person state.
                CameraSample(False, True, False, (1, 110)),
                CameraSample(True, False, False, (1, 120)),
                CameraSample(True, True, True, (1, 130)),
            )
        ):
            now = 100 + 10 * i
            self.sample.return_value = CameraSample(True, True, False, (1, now))
            self.engine.tick(now)
            self.sample.return_value = interruption
            self.engine.tick(now + 9)
        for now, count in ((140, 0), (149, 0), (150, 1), (169, 1), (170, 2)):
            self.sample.return_value = CameraSample(True, True, False, (1, now))
            self.engine.tick(now)
            self.assertEqual(self.send.call_count, count)

    def test_extended_inactivity_tracks_stationary_people_and_brief_motion(self):
        from frigate.app import FrigateApp

        frames, app = Mock(), Mock()
        camera = Mock(frame_shape_yuv=(12, 8))
        camera.detect.width = camera.detect.height = 8
        camera.enabled = camera.detect.enabled = camera.motion.enabled = True
        camera.face_recognition.enabled = camera.lpr.enabled = False
        camera.objects.track = ["person"]
        app.config.cameras = {"front": camera}
        app.config.model_for_camera.return_value = SimpleNamespace(
            attributes_map={}, all_attributes=[], scene="general"
        )
        detector = Mock()
        detector.detect_process.is_alive.return_value = True
        detector.detection_start.value = 0
        app.detection_queues = {"general": detector.detection_queue}
        app.detectors = {"cpu": detector}
        app._alert_detector_ready.side_effect = lambda c: (
            FrigateApp._alert_detector_ready(app, c)
        )
        metrics = Mock()
        metrics.camera_fps.value = 5
        app.camera_metrics = {"front": metrics}
        frames.get.return_value = np.zeros((12, 8), dtype=np.uint8)
        frames.frame_is_current.return_value = True
        state = CameraState("front", app.config, frames, Mock())
        app.detected_frames_processor.get_camera_state.return_value = state
        app.detected_frames_processor.last_motion_detected = {}
        self.engine.sample = lambda c: FrigateApp._alert_camera_sample(app, c)
        compound = self.rule("extended_inactivity", duration_seconds=5)
        motion_only = self.rule("no_motion", duration_seconds=5)
        self.store.save(compound)
        self.store.save(motion_only)
        track = Mock(
            false_positive=True,
            last_updated=0,
            last_published=0,
            new_zone_entered=False,
            obj_data=dict(
                id="p", label="person", sub_label=("Alice", 1), area=4, ratio=1, score=1
            ),
            thumbnail_data=None,
        )
        track.update.return_value = (False,) * 4
        track.is_active.return_value = False
        state.tracked_objects["p"] = track
        with patch("frigate.app.time.time") as clock:

            def frame(
                stamp, quiet_since, *, people=False, motion=False, masks=(), tick=True
            ):
                clock.return_value = stamp
                state.update(
                    "frame",
                    stamp,
                    {"p": {}} if people else {},
                    [(0, 0, 2, 2)] if motion else [],
                    [],
                    masks,
                )
                self.assertEqual(state.quiet_since, quiet_since)
                if tick:
                    self.engine.tick(stamp)

            frame(100, 100, people=True)  # Tentative track does not block.
            frame(103, 100, people=True)
            track.false_positive = False
            frame(104, None, people=True, tick=False)  # Stationary, confirmed.
            frame(105, 105)  # Ended track remains in the map.
            self.send.assert_called_once_with(motion_only, "front")
            frame(109, None, motion=True, tick=False)
            frame(110, 110)
            frame(114, 110)
            self.send.assert_called_once()
            frame(115, 110)
            self.assertEqual(self.send.call_count, 2)
            self.send.assert_called_with(compound, "front")
            frame(116, None, masks=None)
            frame(117, 117)
            frame(130, 130)  # Gap in frames.
            with patch.object(frames, "get", return_value=None):
                frame(131, None)
            frame(132, 132)
            with patch.object(frames, "frame_is_current", return_value=False):
                frame(133, None)
            frame(134, 134)
            for change in (
                patch.object(detector.detect_process, "is_alive", return_value=False),
                patch.dict(app.detection_queues, {"general": object()}),
                patch.object(camera.detect, "enabled", False),
                patch.object(camera.objects, "track", ["car"]),
            ):
                with change:
                    self.assertIsNone(self.engine.sample("front").quiet_interval)
            self.assertEqual(self.engine.sample("front").quiet_interval, (134, 134))
            clock.return_value = 150
            self.assertIsNone(self.engine.sample("front").quiet_interval)

    def test_extended_inactivity_activation_and_filters(self):
        app = FastAPI()
        app.include_router(router)
        app.dispatcher = SimpleNamespace(alert_rules=self.engine)
        camera = SimpleNamespace(
            enabled=True,
            motion=SimpleNamespace(enabled=True),
            detect=SimpleNamespace(enabled=True),
            objects=SimpleNamespace(track=["person"]),
        )
        app.frigate_config = SimpleNamespace(
            proxy=SimpleNamespace(separator=","),
            auth=SimpleNamespace(roles={"admin": []}),
            cameras={"front": camera, "back": SimpleNamespace(enabled=False)},
        )
        body = self.rule("extended_inactivity", camera="front").model_dump()
        with TestClient(app, headers={"remote-role": "admin"}) as client:
            for obj, key, value in (
                (camera, "enabled", False),
                (camera.detect, "enabled", False),
                (camera.motion, "enabled", False),
                (camera.objects, "track", ["dog"]),
            ):
                with patch.object(obj, key, value), self.subTest(key=key):
                    res = client.post("/alert-rules/validate", json=body)
                    self.assertEqual(res.status_code, 422)
                    self.assertEqual(
                        res.json()["detail"], "extended_inactivity_unavailable"
                    )
                    self.assertEqual(
                        client.post(
                            "/alert-rules", json=dict(body, enabled=False)
                        ).status_code,
                        201,
                    )
            self.assertEqual(
                client.post("/alert-rules", json=dict(body, camera="all")).status_code,
                201,
            )
            for change in (
                {"duration_seconds": 0},
                {"zone": "yard"},
                {"object_type": "person"},
                {"minimum_confidence": 0.5},
            ):
                self.assertEqual(
                    client.post(
                        "/alert-rules/validate", json=body | change
                    ).status_code,
                    422,
                )

    def test_offline_recovery_and_repeat(self):
        self.store.save(
            self.rule(
                "camera_offline",
                duration_seconds=10,
                cooldown_seconds=20,
                repeat_while_active=True,
            )
        )
        with patch("frigate.alert_rules.engine.time.monotonic") as clock:
            for now in range(100, 141):
                clock.return_value = now
                if now % 5 == 0 or now == 132:
                    self.engine.enqueue_health(
                        "front",
                        "watchdog",
                        "detect",
                        "offline" if now < 132 else "online",
                    )
                    _, event, _ = self.engine.queue.get_nowait()
                    self.engine.observe_health(event, now, now, now)
                self.engine.tick(now)
                self.assertEqual(
                    self.send.call_count, int(now >= 110) + int(now >= 130)
                )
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

    def test_fall_classifier_to_notification_queues(self):
        from frigate.comms.dispatcher import Dispatcher
        from frigate.embeddings.maintainer import EmbeddingMaintainer

        notifier = Mock()
        notifier.config.notifications.email = "alerts@example.org"
        notifier.web_pushers = {"operator": [Mock()]}
        self.engine.deliver = lambda r, c: WebPushClient.send_rule_alert(notifier, r, c)
        rule = Rule(
            name="Check the hall",
            camera="front",
            enabled=True,
            rule_type="possible_fall",
            notification_channels=["push", "email"],
            cooldown_seconds=0,
        )
        self.store.save(rule)
        estimator = Mock()
        with patch(
            "frigate.data_processing.common.fall_detection.model.load_pose_estimator",
            return_value=estimator,
        ):
            policy = FallDetectionConfig(pose_model_path="/fixture.onnx")
            default = create_live_engine(policy)
            policy.experimental_live_fall = True
            opted_in = create_live_engine(policy)
        incidents = []
        for t, state in FALL:
            track = sample(t, source_kind="live", source_id="front")
            estimator.estimate.return_value = pose(track, state)
            self.assertFalse(default.observe(track).incidents)
            incidents.extend(opted_in.observe(track).incidents)
        (active,) = incidents
        self.assertEqual(
            (active.model_version, active.status), (LIVE_FALL_VERSION, "active")
        )
        dispatcher = Dispatcher.__new__(Dispatcher)
        dispatcher.comms = [self.engine]
        maintainer = Mock(realtime_processors=[], _last_activity_stats=0)
        maintainer.activity.drain.return_value = incidents
        maintainer.requestor.send_data.side_effect = dispatcher._receive
        EmbeddingMaintainer._process_deferred_results(maintainer)
        topic, payload, stamp = self.engine.queue.get_nowait()
        self.assertEqual(topic, "tracked_object_update")
        dispatcher._receive_external(topic, payload)
        self.assertTrue(self.engine.queue.empty())
        for _ in range(2):
            self.engine.observe(topic, payload, stamp)
        notifier.smtp.enqueue.assert_called_once()
        notifier.send_push_notification.assert_called_once()
        message = notifier.send_push_notification.call_args.kwargs["message"]
        self.assertIn("Possible fall on front (experimental classifier)", message)
        self.assertEqual(notifier.smtp.enqueue.call_args.args[-1], message)
        (match,) = self.store.listing()["history"]
        self.assertEqual(match["status"], {"email": "queued", "push": "queued"})
        (token,) = self.store.db.execute("SELECT event_key FROM history").fetchone()
        self.assertEqual(token, active.incident_id)

    def test_fall_updates_require_owner_lifecycle_permission_and_schedule(self):
        from datetime import datetime

        topic = "tracked_object_update"
        monday = datetime(2024, 1, 1, 12).timestamp()
        rule = self.rule("possible_fall", schedule="weekdays", cooldown_seconds=60)
        self.store.save(rule)
        incident = dict(
            incident_id="fall-a",
            source_kind="live",
            source_id="front",
            track_id="p1",
            schema_version=1,
            action="possible_fall",
            status="active",
            onset_s=monday - 1,
            decision_s=monday,
            evidence_score=0.8,
            model_version=LIVE_FALL_VERSION,
        )
        update = dict(
            camera="front",
            id="p1",
            type="activity",
            timestamp=monday,
            incident=incident,
        )

        def observe(event, now=monday):
            self.engine.observe(topic, json.dumps(event), now)

        for bad in (
            {"status": "recovered"},
            {"status": "ended_unobserved"},
            {"source_kind": "upload"},
            {"action": "possible_slip"},
            {"source_id": "other"},
            {"track_id": "other"},
            {"schema_version": 2},
            {"incident_id": ""},
            {"evidence_score": float("nan")},
            {"model_version": None},
            {"end_s": monday},
        ):
            observe(dict(update, incident=incident | bad))
        for bad in (
            None,
            [],
            {"type": "classification"},
            dict(update, incident={}),
            dict(update, camera="other", incident=dict(incident, source_id="other")),
        ):
            observe(bad)
        self.engine.observe(topic, "{", monday)
        observe(update, monday - 86400)
        self.send.assert_not_called()
        observe(update)
        observe(
            dict(update, incident=dict(incident, incident_id="fall-b")), monday + 10
        )
        observe(update, monday + 61)
        self.send.assert_called_once_with(rule, "front")

    def test_fall_activation_requires_configured_live_camera_and_local_model(self):
        app = FastAPI()
        app.include_router(router)
        app.dispatcher = SimpleNamespace(alert_rules=self.engine)
        policy = FallDetectionConfig(experimental_live_fall=True)
        activity = CameraFallDetectionConfig(enabled=True, shadow_mode=False)
        camera = SimpleNamespace(
            enabled=True,
            detect=SimpleNamespace(enabled=True),
            objects=SimpleNamespace(track=["person"]),
            zones={},
            onvif=SimpleNamespace(host="", autotracking=SimpleNamespace(enabled=False)),
            fall_detection=activity,
        )
        app.frigate_config = SimpleNamespace(
            proxy=SimpleNamespace(separator=","),
            auth=SimpleNamespace(roles={"admin": []}),
            fall_detection=policy,
            cameras={"front": camera, "off": SimpleNamespace(enabled=False)},
        )
        with TestClient(app, headers={"remote-role": "admin"}) as client:
            body = self.rule("possible_fall", camera="front").model_dump()
            draft = client.post("/alert-rules", json=dict(body, enabled=False))
            self.assertEqual(draft.status_code, 201, draft.text)
            url = "/alert-rules/" + draft.json()["id"]
            for path in (None, str(self.path)):
                policy.pose_model_path = path
                res = client.put(url, json=body)
                self.assertEqual(res.status_code, 422)
                self.assertEqual(res.json()["detail"], "fall_pose_model_unavailable")
            with patch("frigate.api.alert_rules.verified_pose_bytes"):
                for settings, key, value in (
                    (policy, "experimental_live_fall", False),
                    (activity, "enabled", False),
                    (activity, "shadow_mode", True),
                    (camera.objects, "track", ["dog"]),
                    (camera.detect, "enabled", False),
                    (camera, "enabled", False),
                    (camera.onvif.autotracking, "enabled", True),
                    (camera.onvif, "host", "onvif"),
                    (activity, "required_zones", ["no_people"]),
                ):
                    with self.subTest(field=key), patch.object(settings, key, value):
                        res = client.put(url, json=body)
                        self.assertEqual(res.status_code, 422)
                        self.assertEqual(res.json()["detail"], "live_fall_unavailable")
                camera.onvif.host = "onvif"
                activity.onvif_fixed_view = True
                self.assertEqual(
                    client.put(url, json=dict(body, camera="off")).status_code, 422
                )
                self.assertEqual(
                    client.put(url, json=dict(body, camera="all")).status_code, 200
                )
                for changes in (
                    {"minimum_confidence": 0.5},
                    {"zone": "yard"},
                    {"object_type": "person"},
                ):
                    self.assertEqual(
                        client.post(
                            "/alert-rules/validate", json=body | changes
                        ).status_code,
                        422,
                    )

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
