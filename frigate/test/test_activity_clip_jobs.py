"""Functional tests with generated MP4 pixels and intentionally simulated inference."""

import asyncio
import io
import json
import time
import unittest
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import av
import httpx
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from frigate.api.activity_analysis import router
from frigate.data_processing.common.fall_detection.contracts import (
    ActivityIncident,
    Assessment,
    ObservationResult,
)
from frigate.jobs.activity_analysis import ClipJobs
from frigate.jobs.activity_clip import (
    MAX_OBJECT_LABELS,
    ClipAnalyzer,
    ClipProviders,
    FileDetections,
    FrigateFileTracker,
)

BASE = "/activity-analysis/jobs"
ADMIN = {"remote-role": "admin", "remote-user": "test-admin"}
FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/activity_analysis/v1.json").read_text()
)


def video(pts=(10, 14, 18), *, codec="libx264", rate=20) -> bytes:
    """Encode solid-color synthetic frames at explicit, possibly nonuniform PTS."""
    data = io.BytesIO()
    with av.open(data, "w", format="mp4") as out:
        stream = out.add_stream(codec, rate=rate)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        for tick in pts:
            image = np.zeros((64, 64, 3), np.uint8)
            image[:, :, 0] = 200
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = tick
            frame.time_base = Fraction(1, rate)
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    return data.getvalue()


class SimulatedEngine:
    def __init__(self):
        self.samples = []
        self.ended = []
        self.resets = []

    def observe(self, sample):
        self.samples.append(sample)
        proto = FIXTURE["result"]["incidents"][0].copy()
        proto.pop("schema_version")
        proto["source_id"] = sample.source_id
        return ObservationResult(
            assessments=tuple(
                Assessment(**a) for a in FIXTURE["result"]["classifiers"]
            ),
            incidents=(ActivityIncident(**proto),),
        )

    def end_track(self, key):
        self.ended.append(key)
        return ObservationResult(assessments=(), incidents=())

    def reset(self, key):
        self.resets.append(key)


class ClipHttpTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "private"
        self.engine = SimulatedEngine()
        self.tracker = Mock()
        self.tracker.update.side_effect = lambda frame, pts: {
            "person-1": (0, 0, 0, 0) if pts == 0 else (12, 22, 16, 26)
        }
        self.jobs = ClipJobs(
            self.root,
            ClipAnalyzer(
                lambda: ClipProviders(
                    self.tracker, self.engine, lambda: nullcontext(True)
                )
            ),
            max_bytes=8192,
            ttl=10,
            clock=lambda: self.now,
        )
        self.now = 0.0
        self.jobs.start()
        self.addCleanup(self.jobs.close)
        app = FastAPI()
        # No camera, event DB, MQTT publisher, WS broadcaster or recording service.
        app.frigate_config = SimpleNamespace(
            auth=SimpleNamespace(roles={"admin": [], "viewer": []}, enabled=True),
            proxy=SimpleNamespace(separator=","),
            cameras={},
        )
        app.state.activity_clip_jobs = self.jobs
        app.include_router(router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def submit(self, data):
        return self.client.post(
            BASE, headers=ADMIN, files={"clip": ("../../test.mp4", data, "video/mp4")}
        )

    def finish(self, key):
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            result = self.client.get(f"{BASE}/{key}", headers=ADMIN)
            self.assertEqual(200, result.status_code, result.text)
            if result.json()["status"] not in ("queued", "running"):
                return result.json()
            time.sleep(0.02)
        self.fail("job did not finish")

    def test_real_mp4_fake_engine_matches_v1_and_purges_raw_file(self):
        response = self.submit(video())
        self.assertEqual(response.status_code, 202, response.text)
        key = response.json()["id"]
        self.assertEqual(response.json(), {**FIXTURE["accepted"], "id": key})
        result = self.finish(key)
        expected = json.loads(
            json.dumps(FIXTURE["result"]).replace("synthetic-job", key)
        )
        self.assertEqual(result, expected)
        self.assertEqual([s.source_time_s for s in self.engine.samples], [0.2, 0.4])
        self.assertEqual(self.engine.ended, [("upload", key, "person-1")])
        self.assertEqual(self.engine.resets, [("upload", key)])
        sample = self.engine.samples[-1]
        self.assertEqual(sample.crop_to_frame_transform, (1, 0, 11, 0, 1, 21))
        self.assertTrue(sample.crop.flags.owndata and sample.crop.flags.c_contiguous)
        self.assertGreater(sample.crop[0, 0, 0], 150)
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(
            self.client.delete(f"{BASE}/{key}", headers=ADMIN).status_code, 204
        )
        self.assertEqual(
            self.client.get(f"{BASE}/{key}", headers=ADMIN).status_code, 404
        )

    def test_preserves_nonuniform_pts_and_expires_result(self):
        response = self.submit(video((10, 15, 23)))
        key = response.json()["id"]
        self.assertEqual(self.finish(key)["status"], "success")
        self.assertEqual([s.source_time_s for s in self.engine.samples], [0.25, 0.65])
        self.now = 11
        self.assertEqual(
            self.client.get(f"{BASE}/{key}", headers=ADMIN).status_code, 404
        )

    def test_no_provider_reports_unavailable_not_negative(self):
        self.jobs.analyzer = ClipAnalyzer()
        result = self.finish(self.submit(video()).json()["id"])
        self.assertEqual(
            [a["verdict"] for a in result["classifiers"]], ["unavailable"] * 2
        )
        self.assertEqual(result["coverage"], {"seen": 0, "analyzed": 0, "dropped": 0})

    def test_reject_playlist_wrong_codec_or_overspeed(self):
        for data in (
            b"#EXTM3U\n",
            video(codec="mpeg4"),
            video((0, 1, 2, 3, 4), rate=100),
        ):
            with self.subTest(size=len(data)):
                result = self.finish(self.submit(data).json()["id"])
                self.assertEqual(
                    (result["status"], result["error_code"]),
                    ("failed", "invalid_media"),
                )
                self.assertEqual(list(self.root.iterdir()), [])

    def test_all_routes_require_named_admin_and_builtin_auth(self):
        for method, path in (
            ("post", BASE),
            ("post", f"{BASE}/x/cancel"),
            ("get", f"{BASE}/x"),
            ("delete", f"{BASE}/x"),
        ):
            for headers in (
                {},
                {"remote-role": "admin", "remote-user": "anonymous"},
                {"remote-role": "viewer", "remote-user": "viewer"},
            ):
                self.assertEqual(
                    self.client.request(method, path, headers=headers).status_code, 403
                )
        self.client.app.frigate_config.auth.enabled = False
        self.assertEqual(self.submit(b"x").status_code, 403)

    def test_upload_quota_truncation_duplicate_part_and_chunked_limit(self):
        response = self.client.post(
            BASE, headers=ADMIN, files=[("clip", ("a", b"x")), ("clip", ("b", b"y"))]
        )
        self.assertEqual(response.status_code, 422)
        headers = {**ADMIN, "content-type": "multipart/form-data; boundary=test"}
        start = b'--test\r\nContent-Disposition: form-data; name="clip"; filename="a"\r\n\r\n'
        self.assertEqual(
            self.client.post(
                BASE, headers=headers, content=start + b"data"
            ).status_code,
            422,
        )
        stream = iter([start, b"x" * 4096, b"x" * 4096, b"x", b"\r\n--test--\r\n"])
        self.assertEqual(
            self.client.post(BASE, headers=headers, content=stream).status_code, 413
        )
        self.assertEqual(
            self.client.post(BASE, headers=ADMIN, json={"url": "unused"}).status_code,
            415,
        )
        self.assertEqual(list(self.root.iterdir()), [])

    def test_disconnect_after_partial_body_releases_slot(self):
        async def partial():
            yield b'--test\r\nContent-Disposition: form-data; name="clip"; filename="a"\r\n\r\npartial'
            raise ClientDisconnect()

        async def request():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.client.app),
                base_url="http://test",
            ) as client:
                return await client.post(
                    BASE,
                    headers={
                        **ADMIN,
                        "content-type": "multipart/form-data; boundary=test",
                    },
                    content=partial(),
                )

        self.assertEqual(asyncio.run(request()).status_code, 400)
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(self.submit(b"next").status_code, 202)

    def test_cancel_holds_slot_until_worker_finishes_and_erases_file(self):
        entered = Event()

        def block(path, key, stop, progress):
            entered.set()
            stop.wait(3)
            raise RuntimeError("stopped")

        self.jobs.analyzer.run = block
        key = self.submit(b"x").json()["id"]
        self.assertTrue(entered.wait(2))
        self.assertEqual(self.submit(b"x").status_code, 429)
        self.assertEqual((self.root / f"{key}.mp4").stat().st_mode & 0o777, 0o600)
        self.assertEqual(
            self.client.post(f"{BASE}/{key}/cancel", headers=ADMIN).status_code, 202
        )
        self.assertEqual(self.finish(key)["status"], "cancelled")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_startup_removes_only_abandoned_private_media(self):
        another = ClipJobs(Path(self.temp.name) / "restart")
        another.root.mkdir(mode=0o700)
        stale = another.root / ("f" * 32 + ".mp4")
        keep = another.root / "unrelated"
        stale.touch()
        keep.touch()
        another.start()
        another.close()
        self.assertTrue(keep.exists())
        self.assertFalse(stale.exists())

    def test_real_norfair_confirmation_filters_labels_and_predicted_boxes(self):
        detector = Mock()
        detector.detect.return_value = [
            ("person", 0.95, (0.1, 0.2, 0.6, 0.7)),
            ("car", 1, (0, 0, 1, 1)),
        ]
        tracker = FrigateFileTracker(
            detector, SimpleNamespace(width=32, height=32, input_pixel_format="rgb")
        )
        rgb = np.zeros((64, 128, 3), dtype=np.uint8)
        first = tracker.update(rgb, 0)
        self.assertFalse(first.people)
        self.assertEqual(first.objects, (("person", 0.95), ("car", 1.0)))
        for step in range(1, 5):
            boxes = tracker.update(rgb, step / 5).people
        self.assertEqual(len(boxes), 1)
        np.testing.assert_allclose(list(boxes.values())[0], (25.6, 12.8, 89.6, 64))
        detector.detect.return_value = []
        self.assertEqual(tracker.update(rgb, 1), FileDetections(people={}, objects=()))

    @unittest.skipUnless(
        Path("/cpu_model.tflite").is_file(), "requires stock Frigate image"
    )
    def test_installed_cpu_detector_runs_on_actual_decoded_synthetic_frames(self):
        from frigate.detectors.detector_config import ModelConfig
        from frigate.detectors.plugins.cpu_tfl import CpuDetectorConfig

        config = CpuDetectorConfig(
            type="cpu", num_threads=1, model=ModelConfig(path="/cpu_model.tflite")
        )
        self.jobs.analyzer = ClipAnalyzer(
            lambda: ClipProviders(
                FrigateFileTracker.from_local_model(config),
                self.engine,
                lambda: nullcontext(True),
            )
        )
        result = self.finish(self.submit(video()).json()["id"])
        self.assertEqual(result["status"], "success", result)
        self.assertEqual(result["coverage"]["seen"], 0)
        self.assertEqual(
            result["objects"],
            {
                "detector_ran": True,
                "sampled_frames": 3,
                "labels": [],
                "truncated": False,
            },
        )
        self.assertEqual(
            [a["verdict"] for a in result["classifiers"]], ["insufficient_evidence"] * 2
        )

    def test_all_detector_labels_count_boxes_before_person_confirmation(self):
        detector = Mock()
        box = (0.1, 0.1, 0.2, 0.2)
        detector.detect.side_effect = [
            [
                ("car", 0.91, box),
                ("car", 0.75, box),
                ("person", 0.86, box),
                ("dog", 0.20, box),
                ("invalid", float("nan"), box),
            ],
            [],
            [("custom-label", 0.81, box), ("car", 0.92, box)],
        ]
        model = SimpleNamespace(width=32, height=32, input_pixel_format="rgb")
        self.jobs.analyzer = ClipAnalyzer(
            lambda: ClipProviders(
                FrigateFileTracker(detector, model),
                self.engine,
                lambda: nullcontext(True),
            )
        )
        result = self.finish(self.submit(video()).json()["id"])
        self.assertEqual(result["coverage"]["seen"], 0)
        self.assertFalse(self.engine.samples)
        self.assertEqual(detector.detect.call_count, 3)
        self.assertEqual(
            result["objects"],
            {
                "detector_ran": True,
                "sampled_frames": 3,
                "truncated": False,
                "labels": [
                    {
                        "label": "car",
                        "detections": 3,
                        "max_confidence": 0.92,
                        "first_s": 0,
                        "last_s": 0.4,
                    },
                    {
                        "label": "custom-label",
                        "detections": 1,
                        "max_confidence": 0.81,
                        "first_s": 0.4,
                        "last_s": 0.4,
                    },
                    {
                        "label": "person",
                        "detections": 1,
                        "max_confidence": 0.86,
                        "first_s": 0,
                        "last_s": 0,
                    },
                ],
            },
        )

    def test_excess_labels_are_reported_as_truncated_without_losing_existing_labels(
        self,
    ):
        labels = tuple((str(i), 0.9) for i in range(MAX_OBJECT_LABELS + 1))
        self.tracker.update.side_effect = lambda rgb, pts: FileDetections({}, labels)
        objects = self.finish(self.submit(video()).json()["id"])["objects"]
        self.assertTrue(objects["truncated"])
        self.assertEqual(len(objects["labels"]), MAX_OBJECT_LABELS)
        self.assertTrue(all(o["detections"] == 3 for o in objects["labels"]))

    def test_strongest_experimental_candidate_survives_abstentions_eof_and_tracks(self):
        engine = Mock()
        fall = Assessment(
            action="possible_fall", verdict="unvalidated", model_version="pilot"
        )
        slip = Assessment(
            action="possible_slip", verdict="unavailable", model_version=None
        )
        invalid = ObservationResult(
            assessments=tuple(
                Assessment(
                    action=a.action, verdict="insufficient_evidence", model_version=None
                )
                for a in (fall, slip)
            ),
            incidents=(),
        )

        def evaluate(sample):
            scores = {0.0: 0.7, 0.2: 0.9, 0.6: 0.8}
            if sample.source_time_s not in scores:
                return invalid
            return ObservationResult(
                assessments=(
                    Assessment(
                        action="possible_fall",
                        verdict="unvalidated",
                        model_version="pilot",
                        onset_s=sample.source_time_s,
                        evidence_score=scores[sample.source_time_s],
                    ),
                    invalid.assessments[1],
                ),
                incidents=(),
            )

        engine.observe.side_effect = evaluate
        engine.end_track.return_value = invalid
        self.jobs.analyzer = ClipAnalyzer(
            lambda: ClipProviders(
                self.tracker, engine, lambda: nullcontext(True), initial=(fall, slip)
            )
        )
        self.tracker.update.side_effect = lambda rgb, pts: {
            "first" if pts < 0.6 else "second": (5, 5, 20, 20)
        }
        result = self.finish(self.submit(video((10, 14, 18, 22, 26))).json()["id"])
        best, missing = result["classifiers"]
        self.assertEqual(
            (best["verdict"], best["evidence_score"], best["onset_s"]),
            ("unvalidated", 0.9, 0.2),
        )
        self.assertEqual(missing["verdict"], "unavailable")
        self.assertEqual(result["incidents"], [])
        engine.observe.side_effect = None
        engine.observe.return_value = invalid
        floors = self.finish(self.submit(video()).json()["id"])["classifiers"]
        self.assertEqual([a["verdict"] for a in floors], ["unvalidated", "unavailable"])
        self.assertTrue(all(a["evidence_score"] is None for a in floors))

    def test_startup_denial_prevents_model_loading_and_remains_cancellable(self):
        paused = Event()

        def busy():
            paused.set()
            return nullcontext(False)

        factory = Mock()
        self.jobs.analyzer = ClipAnalyzer(factory, startup_slot=busy)
        key = self.submit(video()).json()["id"]
        self.assertTrue(paused.wait(4))
        self.client.post(f"{BASE}/{key}/cancel", headers=ADMIN)
        self.assertEqual(self.finish(key)["status"], "cancelled")
        factory.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_delete_during_denied_admission_stops_and_cleans_up(self):
        paused = Event()

        def busy():
            paused.set()
            return nullcontext(False)

        self.jobs.analyzer = ClipAnalyzer(
            lambda: ClipProviders(self.tracker, self.engine, busy)
        )
        key = self.submit(video()).json()["id"]
        self.assertTrue(paused.wait(4))
        self.assertEqual(
            self.client.delete(f"{BASE}/{key}", headers=ADMIN).status_code, 204
        )
        self.assertEqual(
            self.client.get(f"{BASE}/{key}", headers=ADMIN).status_code, 404
        )
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertFalse(self.tracker.update.called)
