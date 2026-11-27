"""Live adapter tests with synthetic pixels and a scripted engine, not accuracy tests."""

import json
import tempfile
import threading
import time
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from peewee import SqliteDatabase
from pydantic import ValidationError

from frigate.comms.ws import _classify_outbound, _materialize_for_ws
from frigate.config import FrigateConfig
from frigate.config.fall_detection import CameraFallDetectionConfig, FallDetectionConfig
from frigate.data_processing.common.fall_detection.contracts import (
    ActivityIncident,
    Assessment,
    ObservationResult,
    SourceKey,
    TrackKey,
    TrackSample,
)
from frigate.data_processing.real_time.fall_detection import (
    MAX_PENDING,
    LiveActivityProcessor,
)
from frigate.events.activity import MAX_EVENT_INCIDENTS, merge_activity
from frigate.events.maintainer import EventProcessor, should_update_db
from frigate.events.types import EventStateEnum
from frigate.models import Event


def incident(camera="front", track="p1"):
    return ActivityIncident(
        incident_id=f"{camera}:{track}:1",
        source_kind="live",
        source_id=camera,
        track_id=track,
        action="possible_fall",
        onset_s=100.2,
        decision_s=100.6,
        status="active",
        evidence_score=0.75,
        model_version="synthetic-only",
    )


class FakeEngine:
    def __init__(self):
        self.observed: list[TrackSample] = []
        self.expired: list[TrackKey] = []
        self.resets: list[SourceKey] = []
        self.entered = threading.Event()
        self.gate = threading.Event()
        self.gate.set()
        self.status = "active"
        self.start_after = 0

    def observe(self, sample):
        self.entered.set()
        if not self.gate.wait(3):
            raise TimeoutError("test gate not released")
        self.observed.append(sample)
        item = replace(
            incident(sample.source_id, sample.track_id),
            status=self.status,
            end_s=sample.source_time_s if self.status == "recovered" else None,
        )
        return ObservationResult(
            assessments=(
                Assessment(
                    action="possible_slip", verdict="unvalidated", model_version=None
                ),
            ),
            incidents=(item,) if len(self.observed) > self.start_after else (),
        )

    def end_track(self, key):
        self.expired.append(key)
        return ObservationResult(
            assessments=(),
            incidents=(
                replace(
                    incident(key.source_id, key.track_id), status="ended_unobserved"
                ),
            ),
        )

    def reset(self, source):
        self.resets.append(source)


def obj(t, track="p1", **changes):
    return {
        "id": track,
        "camera": "front",
        "label": "person",
        "sub_label": ("face", 0.97),
        "false_positive": False,
        "frame_time": t,
        "area": 320,
        "box": (8, 8, 24, 28),
        "current_zones": ["floor"],
        "stationary": True,
        "end_time": None,
        **changes,
    }


class TestLiveActivity(unittest.TestCase):
    def setUp(self):
        self.t = 100.0
        self.mono = 0.0
        self.engine = FakeEngine()
        self.global_config = FallDetectionConfig()
        self.factory = Mock(return_value=self.engine)
        self.worker = LiveActivityProcessor(
            self.global_config,
            engine_factory=self.factory,
            wall_time=lambda: self.t,
            monotonic=lambda: self.mono,
        )
        self.addCleanup(self.worker.shutdown)
        self.addCleanup(self.engine.gate.set)
        self.camera = CameraFallDetectionConfig(
            enabled=True, shadow_mode=False, min_area=1
        )
        self.rgb = np.zeros((40, 72, 3), dtype=np.uint8)
        self.rgb[8:28, 8:24] = (210, 20, 60)
        self.frame = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2YUV_I420)

    def until(self, fn):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if fn():
                return
            time.sleep(0.002)
        self.fail("Worker did not reach expected state")

    def send(self, *objects, current=True):
        self.worker.submit_frame(
            "front",
            self.t,
            objects or [obj(self.t)],
            self.frame,
            self.camera,
            lambda: current,
        )

    def analyzed(self, n):
        self.until(lambda: self.worker.status().get("front", {}).get("analyzed") == n)

    def test_rgb_copy_survives_ring_reuse(self):
        self.engine.gate.clear()
        self.send()
        self.assertTrue(self.engine.entered.wait(1))
        self.frame[:] = 0
        self.engine.gate.set()
        self.analyzed(1)
        sample = self.engine.observed[0]
        self.assertEqual(sample.key, TrackKey("live", "front", "p1"))
        self.assertEqual(sample.source_time_s, self.t)
        self.assertEqual(sample.box_xyxy_px, (8, 8, 24, 28))
        a, b, c, d, e, f = sample.crop_to_frame_transform
        self.assertEqual((a, b, d, e), (1, 0, 0, 1))
        np.testing.assert_allclose(
            sample.crop[int(16 - f), int(16 - c)], [210, 20, 60], atol=3
        )
        self.assertTrue(sample.crop.flags.owndata and sample.crop.flags.c_contiguous)

    def test_large_crop_is_bounded_and_odd_slots_are_skipped(self):
        self.frame = np.zeros((900, 1001), dtype=np.uint8)
        self.send()
        self.factory.assert_not_called()
        self.assertEqual(self.worker.status()["front"]["dropped"], 1)
        self.t += 0.25
        self.frame = cv2.cvtColor(
            np.full((600, 1000, 3), 90, dtype=np.uint8), cv2.COLOR_RGB2YUV_I420
        )
        self.send(obj(self.t, box=(0, 0, 1000, 600), area=600000))
        self.analyzed(1)
        sample = self.engine.observed[0]
        self.assertEqual(sample.crop.shape, (384, 640, 3))
        self.assertEqual(
            sample.crop_to_frame_transform, (1000 / 640, 0, 0, 0, 600 / 384, 0)
        )
        np.testing.assert_allclose(sample.crop[120, 120], [90, 90, 90], atol=1)

    def test_only_fresh_confirmed_persons_in_current_zones(self):
        self.camera.required_zones = ["floor"]
        self.send(
            obj(self.t, "dog", label="dog"),
            obj(self.t, "fp", false_positive=True, box=(48, 8, 56, 16)),
            obj(self.t - 0.5, "lost"),
            obj(self.t, "out", current_zones=[], box=(48, 8, 56, 16)),
            obj(self.t, "foreign", camera="back"),
            obj(self.t, "ended", end_time=self.t),
            obj(self.t, "small", area=0, box=(60, 32, 62, 34)),
            obj(self.t),
        )
        self.analyzed(1)
        self.assertEqual([s.track_id for s in self.engine.observed], ["p1"])
        self.send()
        self.t += 0.1
        self.send()
        self.t += 0.2
        self.send(current=False)
        self.assertEqual(self.worker.status()["front"]["dropped"], 1)
        self.assertEqual(len(self.engine.observed), 1)

    def test_reset_suppresses_undelivered_incidents(self):
        self.send()
        self.analyzed(1)
        self.worker.reset("front")
        self.until(lambda: self.engine.resets)
        self.assertEqual(self.worker.drain(), [])

    def test_model_failure_closes_published_incident_without_recovery(self):
        self.send()
        self.analyzed(1)
        self.assertEqual([i.status for i in self.worker.drain()], ["active"])
        self.t += 0.25
        with (
            patch.object(self.engine, "observe", side_effect=RuntimeError("fixture")),
            self.assertLogs(
                "frigate.data_processing.real_time.fall_detection", level="ERROR"
            ),
        ):
            self.send()
            self.until(
                lambda: (
                    self.worker.status()["front"]["classifiers"].get("possible_fall")
                    == "unavailable"
                )
            )
        results = self.worker.drain()
        self.assertEqual([i.status for i in results], ["ended_unobserved"])
        self.assertIsNone(results[0].end_s)

    def test_synthetic_clip_late_incident_and_recovery_without_motion(self):
        from frigate.camera.state import CameraState
        from frigate.embeddings.maintainer import EmbeddingMaintainer
        from frigate.track.norfair_tracker import NorfairTracker
        from frigate.track.object_processing import TrackedObjectProcessor

        with (
            patch("frigate.config.config.PlusApi"),
            patch("frigate.config.config.auto_detect_hwaccel", return_value=[]),
        ):
            config = FrigateConfig.model_validate(
                {
                    "mqtt": {"enabled": False},
                    "models": [
                        {
                            "devices": ["zmq"],
                            "labelmap_path": str(
                                Path(__file__).resolve().parents[2] / "labelmap.txt"
                            ),
                        }
                    ],
                    "cameras": {
                        "front": {
                            "detect": {
                                "enabled": True,
                                "width": 72,
                                "height": 40,
                                "min_initialized": 2,
                                "max_disappeared": 4,
                                "stationary": {"threshold": 2, "classifier": False},
                            },
                            "ffmpeg": {
                                "inputs": [{"path": "synthetic", "roles": ["detect"]}]
                            },
                            "fall_detection": self.camera.model_dump(),
                        }
                    },
                }
            )
        frames = Mock()
        frames.frame_is_current.return_value = True
        tracker = NorfairTracker(config.cameras["front"], Mock())
        state = CameraState("front", config, frames, Mock())
        processor = TrackedObjectProcessor.__new__(TrackedObjectProcessor)
        processor.camera_states = {"front": state}
        processor.event_sender = Mock()
        maintainer = EmbeddingMaintainer.__new__(EmbeddingMaintainer)
        maintainer.config, maintainer.frame_manager = config, frames
        maintainer.activity = self.worker
        maintainer.realtime_processors = []
        maintainer.detection_subscriber = Mock()
        maintainer.event_metadata_publisher = Mock()
        maintainer.event_metadata_publisher.publish.side_effect = (
            lambda payload, topic: processor.update_activity(payload)
        )
        maintainer.requestor = Mock()
        maintainer.metrics = SimpleNamespace(activity_status={})
        maintainer._last_activity_stats = 0.0
        analyzed = 0
        self.engine.start_after = 16
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "synthetic.avi")
            out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 5, (72, 40))
            self.assertTrue(out.isOpened())
            for n in range(38):
                # Detector loss then reappearance creates a different tracker ID.
                frame = self.rgb if n < 25 or n >= 32 else np.zeros_like(self.rgb)
                out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            out.release()
            video = cv2.VideoCapture(path)
            try:
                for n in range(38):
                    available, bgr = video.read()
                    self.assertTrue(available)
                    self.t = 100 + video.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    name = f"synthetic-{n}"
                    frames.get.return_value = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
                    # Detect the synthetic red rectangle from decoded pixels;
                    # this exercises the real tracker, not a primary model.
                    mask = cv2.inRange(bgr, (0, 0, 140), (140, 120, 255))
                    x, y, w, h = cv2.boundingRect(mask)
                    detections = (
                        [
                            (
                                "person",
                                0.98,
                                (x, y, x + w, y + h),
                                w * h,
                                w / h,
                                (0, 0, 72, 40),
                            )
                        ]
                        if h
                        else []
                    )
                    tracker.match_and_update(name, self.t, detections)
                    state.update(
                        name,
                        self.t,
                        {
                            k: {**v, "attributes": []}
                            for k, v in tracker.tracked_objects.items()
                        },
                        [],
                        [],
                    )
                    tracks = [
                        track.to_dict() for track in state.tracked_objects.values()
                    ]
                    maintainer.detection_subscriber.check_for_update.return_value = (
                        "video",
                        ("front", name, self.t, tracks, [], []),
                    )
                    self.engine.status = "recovered" if 22 <= n < 25 else "active"
                    maintainer._process_frame_updates()
                    if any(
                        not o["false_positive"]
                        and o["end_time"] is None
                        and o["frame_time"] == self.t
                        for o in tracks
                    ):
                        analyzed += 1
                        self.analyzed(analyzed)
                    maintainer._process_deferred_results()
            finally:
                video.release()
        transitions = [
            json.loads(call.args[1])
            for call in maintainer.requestor.send_data.call_args_list
        ]
        self.assertEqual(
            [p["incident"]["status"] for p in transitions],
            ["active", "recovered", "active"],
        )
        first, recovered, second = (p["id"] for p in transitions)
        self.assertEqual(first, recovered)
        self.assertNotEqual(first, second)
        self.assertEqual(processor.event_sender.publish.call_count, 3)
        event = processor.event_sender.publish.call_args.args[0][4]
        self.assertEqual(event["activity_incidents"], [transitions[-1]["incident"]])
        self.assertFalse(event["has_clip"] or event["has_snapshot"])
        first_obj = state.tracked_objects[first].to_dict()
        self.assertTrue(first_obj["stationary"])
        self.assertEqual(first_obj["activity_incidents"][0]["status"], "recovered")
        self.assertFalse(
            any(105 <= s.source_time_s < 106.4 for s in self.engine.observed)
        )
        self.assertEqual(
            self.worker.status()["front"]["classifiers"]["possible_slip"], "unvalidated"
        )

    def test_full_queue_does_not_block_expiry_or_reset(self):
        self.send()
        self.analyzed(1)
        self.assertEqual([i.status for i in self.worker.drain()], ["active"])
        self.engine.gate.clear()
        self.engine.entered.clear()
        self.t += 0.25
        self.send(obj(self.t, "block"))
        self.assertTrue(self.engine.entered.wait(1))
        self.t += 0.25
        self.send(
            *(
                obj(self.t, str(n), box=(6 * n, 0, 6 * n + 2, 4))
                for n in range(MAX_PENDING + 3)
            )
        )
        self.assertEqual(len(self.worker._pending), MAX_PENDING)
        self.assertGreaterEqual(self.worker.status()["front"]["dropped"], 3)
        self.worker.expire("front", "p1")
        self.worker.reset("front")
        self.engine.gate.set()
        self.until(lambda: SourceKey("live", "front") in self.engine.resets)
        self.assertIn(TrackKey("live", "front", "p1"), self.engine.expired)
        self.assertEqual([i.status for i in self.worker.drain()], ["ended_unobserved"])
        self.assertEqual(len(self.engine.observed), 2)
        self.assertNotIn("front", self.worker.status())

    def test_other_person_in_crop_is_ambiguous_even_outside_zone(self):
        self.camera.required_zones = ["floor"]
        self.send(
            obj(self.t), obj(self.t, "other", box=(22, 12, 36, 30), current_zones=[])
        )
        self.factory.assert_not_called()
        self.assertEqual(self.worker.status()["front"]["dropped"], 1)

    def test_restart_does_not_end_other_camera_with_same_track_id(self):
        self.send()
        self.analyzed(1)
        self.worker.submit_frame(
            "back",
            self.t,
            [obj(self.t, camera="back")],
            self.frame,
            self.camera,
            lambda: True,
        )
        self.until(lambda: self.worker.status().get("back", {}).get("analyzed") == 1)
        self.worker.reset("front")
        self.until(lambda: self.engine.resets)
        self.assertEqual(self.engine.resets, [SourceKey("live", "front")])
        self.assertEqual(self.engine.expired, [TrackKey("live", "front", "p1")])

    def test_reject_old_frames_and_slow_inference(self):
        self.send(obj(self.t - 2))
        self.worker.submit_frame(
            "back",
            self.t - 2,
            [obj(self.t - 2, camera="back")],
            self.frame,
            self.camera,
            lambda: True,
        )
        self.assertEqual(self.worker.status()["back"]["dropped"], 1)
        self.t += 0.25
        self.engine.gate.clear()
        self.send()
        self.assertTrue(self.engine.entered.wait(1))
        self.mono += 5
        self.engine.gate.set()
        self.until(lambda: self.engine.expired)
        self.assertEqual(self.worker.drain(), [])
        self.assertEqual(self.worker.status()["front"]["analyzed"], 0)

    def test_shadow_and_disabled_do_not_publish(self):
        self.camera.enabled = False
        self.send()
        self.factory.assert_not_called()
        self.camera.enabled = self.camera.shadow_mode = True
        self.send()
        self.analyzed(1)
        self.assertEqual(self.worker.drain(), [])

    def test_unavailable_does_not_retry_each_frame(self):
        self.factory.side_effect = FileNotFoundError("synthetic missing model")
        with self.assertLogs(
            "frigate.data_processing.real_time.fall_detection", level="ERROR"
        ):
            self.send()
            self.until(
                lambda: (
                    self.worker.status()["front"]["classifiers"].get("possible_fall")
                    == "unavailable"
                )
            )
        self.t += 0.25
        self.send()
        self.assertEqual(self.factory.call_count, 1)
        self.assertEqual(self.worker.drain(), [])
        self.factory.side_effect = None
        self.worker.reconfigure(FallDetectionConfig())
        self.t += 0.25
        self.send()
        self.analyzed(1)


class TestActivityDelivery(unittest.TestCase):
    def test_bounded_irreversible_merge_and_owner_check(self):
        active = asdict(incident())
        recovered = {**active, "status": "recovered", "end_s": 100.4}
        self.assertIsNone(merge_activity([active], active, "front", "p1"))
        self.assertEqual(
            merge_activity([active], recovered, "front", "p1"), [recovered]
        )
        self.assertIsNone(merge_activity([recovered], active, "front", "p1"))
        self.assertIsNone(merge_activity([], active, "back", "p1"))
        self.assertIsNone(
            merge_activity([], {**active, "source_kind": "upload"}, "front", "p1")
        )
        existing = [
            {**active, "incident_id": str(n)} for n in range(MAX_EVENT_INCIDENTS)
        ]
        self.assertIsNone(merge_activity(existing, active, "front", "p1"))

    def test_existing_websocket_policy_scopes_activity(self):
        config = SimpleNamespace(
            cameras={"front": None, "back": None},
            auth=SimpleNamespace(roles={"limited": ["front"]}),
            proxy=SimpleNamespace(separator=","),
        )
        client = SimpleNamespace(environ={"HTTP_REMOTE_ROLE": "limited"})
        topic = "tracked_object_update"
        scope = _classify_outbound(topic, set(config.cameras), set())
        for camera in ("front", "back"):
            payload = {
                "camera": camera,
                "type": "activity",
                "id": "p1",
                "incident": asdict(incident(camera)),
            }
            message = json.dumps(payload)
            actual = _materialize_for_ws(client, topic, message, scope, payload, config)
            self.assertEqual(actual, message if camera == "front" else None)

    def test_stored_person_data_survives_normal_and_post_expiry_updates(self):
        db = SqliteDatabase(":memory:")
        self.addCleanup(db.close)
        with db.bind_ctx([Event]):
            # The migrated event table allows these legacy fields to be NULL.
            columns = ", ".join(
                f'"{f.column_name}"'
                for f in Event._meta.sorted_fields
                if f.name != "id"
            )
            db.execute_sql(f"CREATE TABLE event (id TEXT PRIMARY KEY, {columns})")
            processor = EventProcessor.__new__(EventProcessor)
            config = Mock()
            config.cameras = {
                "front": SimpleNamespace(detect=SimpleNamespace(width=72, height=40))
            }
            config.model_for_camera.return_value = SimpleNamespace(
                model_hash="synthetic", model_type="mock"
            )
            config.devices_for_model.return_value = [SimpleNamespace(detector="mock")]
            config.classification.custom = {}
            processor.config = config
            processor.event_end_publisher = Mock()
            event = {
                **obj(100),
                "stationary": True,
                "has_clip": True,
                "has_snapshot": False,
                "top_score": 0.9,
                "entered_zones": [],
                "average_estimated_speed": 0,
                "velocity_angle": 0,
                "path_data": [],
                "recognized_license_plate": None,
                "snapshot": None,
                "start_time": 100,
            }
            processor.events_in_process = {"p1": event}
            active = asdict(incident())
            change = {**event, "activity_incidents": [active]}
            self.assertTrue(should_update_db(event, change))
            self.assertFalse(
                should_update_db(
                    {**event, "has_clip": False}, {**change, "has_clip": False}
                )
            )
            processor.handle_object_detection(EventStateEnum.update, "front", change)
            processor.handle_object_detection(
                EventStateEnum.end, "front", {**change, "end_time": 102}
            )
            terminal = {**active, "status": "ended_unobserved", "end_s": None}
            processor.update_finished_activity(
                "front", {"incident": terminal, "id": "p1"}
            )
            processor.update_finished_activity(
                "front", {"incident": active, "id": "p1"}
            )
            saved = Event.get_by_id("p1")
            self.assertEqual(saved.data["activity_incidents"], [terminal])
            self.assertEqual((saved.label, saved.sub_label), ("person", "face"))
            self.assertTrue(saved.has_clip)
            self.assertFalse(saved.has_snapshot)
            self.assertIsNotNone(saved.end_time)
            # A service interruption can prevent a track's expiry message.
            Event.update(
                end_time=None, data=Event.data.update({"activity_incidents": [active]})
            ).where(Event.id == "p1").execute()
            processor.close_interrupted_events()
            saved = Event.get_by_id("p1")
            self.assertEqual(saved.data["activity_incidents"], [terminal])
            self.assertEqual(saved.end_time, saved.start_time + 30)

    def test_camera_config_bounds_default_and_inheritance(self):
        self.assertFalse(FallDetectionConfig().enabled)
        camera = CameraFallDetectionConfig()
        self.assertEqual(
            camera.viewpoint_limit("configured", False), "onvif_viewpoint_unverified"
        )
        camera.onvif_fixed_view = True
        self.assertIsNone(camera.viewpoint_limit("configured", False))
        self.assertEqual(
            camera.viewpoint_limit("configured", True), "unsupported_autotracking"
        )
        with self.assertRaises(ValidationError):
            FallDetectionConfig(max_gap_s=4, history_s=2)
        with self.assertRaises(ValidationError):
            CameraFallDetectionConfig(sample_fps=0)
        cam = {
            "detect": {"width": 64, "height": 64},
            "ffmpeg": {"inputs": [{"path": "synthetic", "roles": ["detect"]}]},
        }
        raw = {
            "mqtt": {"enabled": False},
            "models": [
                {
                    "devices": ["zmq"],
                    "labelmap_path": str(
                        Path(__file__).resolve().parents[2] / "labelmap.txt"
                    ),
                }
            ],
            "cameras": {
                "front": cam,
                "back": {**cam, "fall_detection": {"enabled": False}},
            },
            "fall_detection": {"enabled": True, "sample_fps": 3, "device": "GPU"},
        }
        with (
            patch("frigate.config.config.PlusApi"),
            patch("frigate.config.config.auto_detect_hwaccel", return_value=[]),
        ):
            config = FrigateConfig.model_validate(raw)
        self.assertTrue(config.cameras["front"].fall_detection.enabled)
        self.assertFalse(config.cameras["back"].fall_detection.enabled)
        self.assertEqual(config.cameras["front"].fall_detection.sample_fps, 3)
        self.assertEqual(config.cameras["front"].detect.fps, 5)
