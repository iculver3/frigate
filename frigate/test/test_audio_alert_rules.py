"""Exercise microphone alert rules without live cameras or notification delivery."""

import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from frigate.alert_rules.audio import AudioChunk
from frigate.alert_rules.engine import AlertRules
from frigate.alert_rules.store import AUDIO_LABELS, Rule, RuleStore
from frigate.api.alert_rules import router
from frigate.camera.activity_manager import AudioActivityManager
from frigate.comms.dispatcher import Dispatcher
from frigate.const import UPDATE_AUDIO_ACTIVITY
from frigate.events.audio import AudioEventMaintainer, AudioTfl


class TestAudioAlertRules(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = RuleStore(Path(tmp.name) / "rules.sqlite")
        self.addCleanup(self.store.db.close)
        self.send = Mock(return_value={"email": "queued"})
        self.engine = AlertRules(
            self.store,
            threading.Event(),
            Mock(),
            lambda: ["front", "back"],
            lambda _: True,
            self.send,
        )
        self.camera = SimpleNamespace(
            name="front",
            enabled=True,
            ffmpeg=SimpleNamespace(inputs=[SimpleNamespace(roles=["audio"])]),
            audio=SimpleNamespace(
                enabled=True,
                listen=["shatter", "gunshot", "fire_alarm"],
                min_volume=500,
                filters={},
                max_not_heard=30,
            ),
        )

    def rule(self, kind, **kwargs):
        return Rule(
            name=kind,
            enabled=True,
            rule_type=kind,
            notification_channels=["email"],
            cooldown_seconds=kwargs.pop("cooldown_seconds", 0),
            **kwargs,
        )

    def level(self, second, seq, rms=1001, camera="front", delay=0):
        self.engine.observe_audio(
            AudioChunk(camera, second, seq, rms, ()), second + delay
        )

    def test_loud_crossings_are_strict_and_independent(self):
        rule = self.rule("loud_noise", audio_threshold_rms=1000)
        key = self.store.save(rule)
        self.level(100, 1, 1000)
        self.level(101, 2, delay=10)
        self.send.assert_not_called()
        self.level(102, 3)
        self.level(103, 4)
        self.level(103, 4)
        self.send.assert_called_once_with(rule, "front")
        self.level(103, 4, camera="back")
        self.level(104, 5, 0)
        self.level(105, 6)
        self.assertEqual(
            [c.args[1] for c in self.send.call_args_list], ["front", "back", "front"]
        )
        self.store.save(self.rule("loud_noise", audio_threshold_rms=1500), key)
        self.level(106, 7)
        self.assertEqual(self.send.call_count, 3)
        self.store.delete(key)
        self.assertFalse(self.store.audio_targets)

    def test_extended_noise_requires_observed_audio_and_respects_repeat(self):
        rule = self.rule(
            "extended_loud_noise",
            duration_seconds=2,
            audio_threshold_rms=1000,
            repeat_while_active=True,
            cooldown_seconds=4,
        )
        self.store.save(rule)
        self.level(100, 1)
        self.level(101, 2)
        self.level(102, 3, 1000)
        self.level(103, 4)
        self.level(104, 6)  # Missing sample, even with plausible timestamps.
        self.level(106, 7)
        self.level(107, 5000)  # Restarted capture.
        self.engine.tick(120)
        self.level(121, 5001)
        self.engine.permitted = lambda _: False
        self.level(122, 5002)
        self.engine.permitted = lambda _: True
        for now in (123, 124, 125):
            self.level(now, now + 4880)
        self.send.assert_not_called()
        self.level(126, 5006)
        self.send.assert_called_once_with(rule, "front")
        for now in (127, 128, 129, 130):
            self.level(now, now + 4880)
        self.assertEqual(self.send.call_count, 2)

    def test_classified_rules_use_current_audio_pipeline_and_stable_event_ids(self):
        for kind in AUDIO_LABELS:
            self.store.save(self.rule(kind, minimum_confidence=0.85))
        config = SimpleNamespace(cameras={"front": self.camera})
        dispatch = Dispatcher.__new__(Dispatcher)
        dispatch.config, dispatch.comms, dispatch.alert_rules = config, [], self.engine
        manager = dispatch.audio_activity = AudioActivityManager.__new__(
            AudioActivityManager
        )
        manager.config, manager.current_audio_detections = config, {"front": {}}
        manager.publish, manager.event_metadata_publisher = dispatch.publish, Mock()
        worker = AudioEventMaintainer.__new__(AudioEventMaintainer)
        worker.camera_config = self.camera
        worker.stop_event = worker.camera_stop_event = threading.Event()
        worker.metrics, worker.logger, worker.detection_publisher = (
            Mock(),
            Mock(),
            Mock(),
        )
        worker.transcription_processor = None
        worker.shape, worker.sample_sequence = (15600,), 100
        worker.requestor = Mock()
        worker.requestor.send_data.side_effect = dispatch._receive
        detector = worker.detector = AudioTfl.__new__(AudioTfl)
        detector.stop_event = worker.stop_event
        labels = (
            (Path(__file__).resolve().parents[2] / "audio-labelmap.txt")
            .read_text()
            .splitlines()
        )
        detector._default_labels = dict(enumerate(labels))
        detector.update_labelmap({})
        detector._detect_raw = Mock()

        def hear(stamp, predictions, volume=1000):
            detector._detect_raw.return_value = np.array(
                [
                    [labels.index(label), score, -1, -1, -1, -1]
                    for label, score in predictions
                ]
            )
            with patch("frigate.events.audio.time.time", return_value=stamp):
                worker.detect_audio(np.full(worker.shape, volume, dtype=np.int16))
            _, chunk, _ = self.engine.queue.get_nowait()
            self.engine.observe_audio(chunk, stamp)

        self.camera.audio.listen += ["glass", "bang", "fireworks", "alarm"]
        hear(100, [("glass", 0.99), ("bang", 0.98), ("fireworks", 0.97)])
        hear(101, [("shatter", 0.82), ("gunshot", 0.79), ("siren", 0.99)])
        self.send.assert_not_called()
        for stamp in (102, 103):
            alarm = [("fire_alarm", 0.9), ("alarm", 0.89)]
            hear(
                stamp,
                [
                    ("shatter", 0.98),
                    ("gunshot", 0.94),
                    *(alarm if stamp == 102 else reversed(alarm)),
                ],
            )
        self.assertCountEqual(
            [c.args[0].rule_type for c in self.send.call_args_list], AUDIO_LABELS
        )
        self.assertEqual(len(self.store.listing()["history"]), 3)
        calls = detector._detect_raw.call_count
        hear(104, [("gunshot", 0.99)], volume=1)
        self.assertEqual(detector._detect_raw.call_count, calls)
        self.assertEqual(self.send.call_count, 3)
        dispatch._receive_external(
            UPDATE_AUDIO_ACTIVITY, {"front": {"detections": [("gunshot", 1)]}}
        )
        dispatch._receive_external("front/audio/gunshot", "ON")
        self.assertTrue(self.engine.queue.empty())

    def test_activation_requires_an_audio_input_and_matching_listen_label(self):
        app = FastAPI()
        app.include_router(router)
        app.dispatcher = SimpleNamespace(alert_rules=self.engine)
        app.frigate_config = SimpleNamespace(
            proxy=SimpleNamespace(separator=","),
            auth=SimpleNamespace(roles={"admin": []}),
            cameras={"front": self.camera, "back": SimpleNamespace(enabled=False)},
        )
        with TestClient(app, headers={"remote-role": "admin"}) as client:
            for kind in ("loud_noise", "extended_loud_noise", *AUDIO_LABELS):
                fields = {} if kind in AUDIO_LABELS else {"audio_threshold_rms": 1000}
                if kind == "extended_loud_noise":
                    fields["duration_seconds"] = 30
                body = self.rule(kind, **fields).model_dump()

                def validate(**updates):
                    return client.post("/alert-rules/validate", json=body | updates)

                with self.subTest(kind=kind):
                    self.assertEqual(validate().status_code, 200)
                    self.assertEqual(validate(camera="back").status_code, 422)
                    self.assertEqual(validate(zone="yard").status_code, 422)
                    for obj, field, value in (
                        (self.camera.audio, "enabled", False),
                        (self.camera.ffmpeg, "inputs", []),
                    ):
                        with patch.object(obj, field, value):
                            self.assertEqual(validate(enabled=False).status_code, 200)
                            self.assertEqual(
                                validate().json()["detail"],
                                "audio_detection_unavailable",
                            )
                    with patch.object(self.camera.audio, "listen", ["speech"]):
                        self.assertEqual(
                            validate().status_code, 422 if kind in AUDIO_LABELS else 200
                        )
                    if kind in AUDIO_LABELS:
                        self.assertEqual(
                            validate(minimum_confidence=0.95).status_code, 200
                        )
                        self.assertEqual(
                            validate(audio_threshold_rms=200).status_code, 422
                        )
                    else:
                        for threshold in (None, -1, 32768):
                            self.assertEqual(
                                validate(audio_threshold_rms=threshold).status_code, 422
                            )
