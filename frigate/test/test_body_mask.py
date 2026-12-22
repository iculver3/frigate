"""Tests for the opt-in body mask on live detection frames."""

import unittest
from itertools import islice
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from frigate.api import media
from frigate.api.auth import require_admin_by_default
from frigate.camera.state import CameraState
from frigate.util.body_mask import PersonMask, mask_person_bodies, snapshot_person_masks


class TestBodyMask(unittest.TestCase):
    def setUp(self):
        self.source = np.full((40, 60, 3), (60, 110, 150), dtype=np.uint8)
        self.person = PersonMask((10, 5, 25, 32), (14, 6, 20, 12))

    def test_face_and_background_unchanged_body_opaque(self):
        frame = self.source.copy()
        mask_person_bodies(frame, (self.person,))
        expected = self.source.copy()
        expected[5:33, 10:26] = 0
        expected[6:13, 14:21] = self.source[6:13, 14:21]
        np.testing.assert_array_equal(frame, expected)

    def test_missing_face_and_boxes_at_frame_edges(self):
        frame = self.source.copy()
        mask_person_bodies(frame, (PersonMask((-10, -10, 8, 48), None),))
        self.assertFalse(frame[:, :9].any())
        np.testing.assert_array_equal(frame[:, 9:], self.source[:, 9:])

    def test_face_localized_in_person_crop(self):
        frame = self.source.copy()
        with patch(
            "frigate.util.body_mask._locate_face", return_value=(4, 1, 10, 7)
        ) as locate:
            mask_person_bodies(frame, (PersonMask(self.person.body, None),))
        self.assertEqual(locate.call_args.args[0].shape, (28, 16, 3))
        self.assertTrue(frame[6:13, 14:21].all())
        self.assertFalse(frame[13:33, 10:26].any())

    def test_intersection_never_restores_another_body(self):
        other = PersonMask((18, 5, 31, 36), None)
        for people in ((other, self.person), (self.person, other)):
            frame = self.source.copy()
            mask_person_bodies(frame, people)
            self.assertFalse(frame[5:37, 18:32].any())
            self.assertTrue(frame[6:13, 14:18].all())

    def test_snapshot_detaches_boxes_and_rejects_stale_faces(self):
        face = [14, 6, 20, 12]
        obj = {
            "label": "person",
            "frame_time": 1.0,
            "box": self.person.body,
            "estimate": (9, 8, 22, 35),
            "attributes": [{"label": "face", "score": 0.9, "box": face}],
        }
        snapshot = snapshot_person_masks([obj, {"label": "dog"}], 1.0)
        face[0] = 16
        self.assertEqual(snapshot, (self.person,))
        self.assertEqual(
            snapshot_person_masks([obj], 2.0), (PersonMask((9, 5, 25, 35), None),)
        )

    def test_feed_requires_camera_access_and_requests_only_masked_frames(self):
        app = FastAPI(dependencies=[Depends(require_admin_by_default())])
        app.include_router(media.router)
        camera = SimpleNamespace(detect=SimpleNamespace(fps=5, height=40))
        app.frigate_config = SimpleNamespace(
            cameras={"front": camera, "back": camera},
            auth=SimpleNamespace(roles={"limited": ["front"]}),
        )
        processor = app.detected_frames_processor = Mock()
        processor.get_current_frame.return_value = None
        headers = {"remote-user": "fixture", "remote-role": "limited"}
        # Bound the real MJPEG generator to one part so TestClient can finish.
        stream = media.imagestream
        with (
            TestClient(app) as client,
            patch.object(
                media, "imagestream", side_effect=lambda *args: islice(stream(*args), 1)
            ),
        ):
            self.assertEqual(client.get("/front/body-mask.mjpeg").status_code, 401)
            self.assertEqual(
                client.get("/back/body-mask.mjpeg", headers=headers).status_code, 403
            )
            processor.get_current_frame.assert_not_called()
            response = client.get("/front/body-mask.mjpeg", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        processor.get_current_frame.assert_called_once_with(
            "front", {"person_bodies": True}
        )
        jpeg = response.content.partition(b"\r\n\r\n")[2].removesuffix(b"\r\n\r\n")
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape[0], 40)
        self.assertLessEqual(image.max(), 1)  # JPEG can round solid black to 1.

    def test_running_viewer_feed_stops_before_next_revoked_frame(self):
        processor = Mock()
        processor.get_current_frame.return_value = self.source
        request = SimpleNamespace(
            headers={"remote-user": "alice", "remote-role": "viewer"},
            app=SimpleNamespace(frigate_config=Mock()),
        )
        with (
            patch.object(media.time, "sleep"),
            patch.object(
                media, "check_camera_access", side_effect=[True, False]
            ) as access,
        ):
            frames = media.imagestream(processor, "front", 5, 40, {}, request)
            self.assertTrue(next(frames).startswith(b"--frame"))
            with self.assertRaises(StopIteration):
                next(frames)
        processor.get_current_frame.assert_called_once_with("front", {})
        access.assert_called_with(
            "viewer", "front", request.app.frigate_config, "alice"
        )

    def test_new_person_is_covered_before_tracking_initializes(self):
        self.assertEqual(
            snapshot_person_masks([], 1.0, [self.person.body]),
            (PersonMask(self.person.body, None),),
        )

    def test_masks_stay_paired_with_last_readable_frame(self):
        config, frames = Mock(), Mock()
        camera = Mock(frame_shape_yuv=(60, 60))
        camera.detect.width, camera.detect.height = 60, 40
        camera.objects.track = ["person"]
        camera.face_recognition.enabled = camera.lpr.enabled = False
        config.cameras = {"cam": camera}
        config.model_for_camera.return_value.attributes_map = {}
        state = CameraState("cam", config, frames, Mock())
        frames.frame_is_current.return_value = True
        frames.get.return_value = cv2.cvtColor(self.source, cv2.COLOR_BGR2YUV_I420)
        with patch("frigate.camera.state.TrackedObject") as track:
            obj = {
                "id": "a",
                "label": "person",
                "frame_time": 1.0,
                "box": self.person.body,
                "area": 448,
                "region": (0, 0, 59, 39),
                "score": 0.9,
                "attributes": [
                    {"label": "face", "box": self.person.face, "score": 0.9}
                ],
            }
            track.return_value.obj_data = obj.copy()
            track.return_value.false_positive = True
            state.update(
                "one", 1.0, {"a": obj}, [], [], snapshot_person_masks([obj], 1.0)
            )
            normal = state.get_current_frame()
            masked = state.get_current_frame({"person_bodies": True})
            self.assertFalse(masked[13:33, 10:26].any())
            np.testing.assert_array_equal(masked[6:13, 14:21], normal[6:13, 14:21])
            frames.get.return_value = None
            state.update("missing", 2.0, {}, [], [])
            np.testing.assert_array_equal(
                state.get_current_frame({"person_bodies": True}), masked
            )
            np.testing.assert_array_equal(state.get_current_frame(), normal)
            self.assertTrue(normal.all())
            frames.get.return_value = cv2.cvtColor(self.source, cv2.COLOR_BGR2YUV_I420)
            state.update("detect-off", 3.0, {}, [], [], None)
            self.assertFalse(state.get_current_frame({"person_bodies": True}).any())
            frames.frame_is_current.return_value = False
            state.update("recycled", 4.0, {}, [], [], ())
            self.assertFalse(state.get_current_frame({"person_bodies": True}).any())
