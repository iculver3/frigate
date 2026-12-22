"""Tests for JSMPEG websocket authorization."""

import multiprocessing as mp
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from peewee import SqliteDatabase

from frigate.config import AuthConfig, FrigateConfig
from frigate.models import User
from frigate.output.ws_auth import (
    SharedCameraGroups,
    send_camera_chunk,
    ws_has_camera_access,
)


class TestWsHasCameraAccess(unittest.TestCase):
    def setUp(self):
        self.config = FrigateConfig(
            mqtt={"host": "mqtt"},
            auth={"roles": {"limited_user": ["front_door"]}},
            camera_groups={"house": {"cameras": ["front_door"]}},
            cameras={
                "front_door": {
                    "ffmpeg": {
                        "inputs": [
                            {"path": "rtsp://10.0.0.1:554/video", "roles": ["detect"]}
                        ]
                    },
                    "detect": {"height": 1080, "width": 1920, "fps": 5},
                },
                "back_door": {
                    "ffmpeg": {
                        "inputs": [
                            {"path": "rtsp://10.0.0.2:554/video", "roles": ["detect"]}
                        ]
                    },
                    "detect": {"height": 1080, "width": 1920, "fps": 5},
                },
            },
        )

    def _make_ws(self, role: str):
        return SimpleNamespace(environ={"HTTP_REMOTE_ROLE": role})

    def test_restricted_role_only_gets_allowed_camera(self):
        ws = self._make_ws("limited_user")
        self.assertTrue(ws_has_camera_access(ws, "front_door", self.config))
        self.assertFalse(ws_has_camera_access(ws, "back_door", self.config))

    def test_viewer_without_identity_has_no_cameras(self):
        ws = self._make_ws("viewer")
        self.assertFalse(ws_has_camera_access(ws, "front_door", self.config))

    def test_viewer_socket_uses_current_group_assignment(self):
        ws = self._make_ws("viewer")
        ws.environ["HTTP_REMOTE_USER"] = "alice"
        db = SqliteDatabase(":memory:")
        with db, db.bind_ctx([User]):
            db.create_tables([User])
            User.create(
                username="alice",
                role="viewer",
                password_hash="",
                notification_tokens=[],
                camera_groups=["house"],
            )
            self.assertTrue(ws_has_camera_access(ws, "front_door", self.config))
            self.assertFalse(ws_has_camera_access(ws, "back_door", self.config))
            User.set_by_id("alice", {User.camera_groups: []})
            self.assertFalse(ws_has_camera_access(ws, "front_door", self.config))

    def test_queued_chunk_refreshes_shared_topology_without_a_broadcast(self):
        ws = self._make_ws("viewer")
        ws.environ["HTTP_REMOTE_USER"] = "alice"
        ws.send = Mock()
        db = SqliteDatabase(":memory:")
        with mp.Manager() as manager, db, db.bind_ctx([User]):
            db.create_tables([User])
            User.create(
                username="alice",
                role="viewer",
                password_hash="",
                notification_tokens=[],
                camera_groups=["house"],
            )
            shared = SharedCameraGroups(self.config, manager)
            ws.refresh_viewer_groups = shared.refresh
            send_camera_chunk(ws, "front_door", self.config, b"frame")
            materialize = ws.send.call_args.args[0]
            self.assertEqual(materialize(), b"frame")

            updated = self.config.model_copy(deep=True)
            updated.camera_groups["house"].cameras = ["back_door"]
            writer = mp.Process(target=shared.install, args=(updated,))
            writer.start()
            writer.join(timeout=5)
            self.assertEqual(writer.exitcode, 0)
            self.assertEqual(self.config.camera_groups["house"].cameras, ["front_door"])
            self.assertIsNone(materialize())
            self.assertTrue(ws_has_camera_access(ws, "back_door", self.config))

            # A failed swap must not make the last successful snapshot current.
            invalid = updated.model_copy(update={"camera_groups": {"house": None}})
            with self.assertRaises(AttributeError):
                shared.install(invalid)
            self.assertFalse(ws_has_camera_access(ws, "back_door", self.config))

    def test_birdseye_requires_unrestricted_access(self):
        self.assertTrue(
            ws_has_camera_access(self._make_ws("admin"), "birdseye", self.config)
        )
        self.assertFalse(
            ws_has_camera_access(self._make_ws("viewer"), "birdseye", self.config)
        )
        self.assertFalse(
            ws_has_camera_access(self._make_ws("limited_user"), "birdseye", self.config)
        )

    def test_replaced_auth_config_revokes_camera(self):
        ws = self._make_ws("limited_user")
        self.assertTrue(ws_has_camera_access(ws, "front_door", self.config))

        self.config.auth = AuthConfig(roles={"limited_user": ["back_door"]})
        self.assertFalse(ws_has_camera_access(ws, "front_door", self.config))
        self.assertTrue(ws_has_camera_access(ws, "back_door", self.config))

    def test_native_role_change_invalidates_queued_video(self):
        ws = self._make_ws("admin")
        ws.environ.update(HTTP_REMOTE_USER="alice", HTTP_REMOTE_AUTH_NATIVE="1")
        ws.send = Mock()
        db = SqliteDatabase(":memory:")
        with db, db.bind_ctx([User]):
            db.create_tables([User])
            User.create(
                username="alice", role="admin", password_hash="", notification_tokens=[]
            )
            send_camera_chunk(ws, "birdseye", self.config, b"frame")
            materialize = ws.send.call_args.args[0]
            self.assertEqual(materialize(), b"frame")
            User.set_by_id("alice", {User.role: "viewer"})
            self.assertIsNone(materialize())
            self.assertFalse(ws_has_camera_access(ws, "front_door", self.config))
