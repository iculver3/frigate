"""Viewer camera scope across REST lists and dashboard configuration."""

from copy import deepcopy
from unittest.mock import Mock

from frigate.models import (
    Event,
    Export,
    ExportCase,
    Recordings,
    ReviewSegment,
    User,
    UserReviewStatus,
)
from frigate.test.http_api.base_http_test import AuthTestClient, BaseTestHttp


class TestViewerScope(BaseTestHttp):
    def setUp(self):
        super().setUp(
            [
                Event,
                Export,
                ExportCase,
                Recordings,
                ReviewSegment,
                User,
                UserReviewStatus,
            ]
        )
        self.minimal_config["cameras"]["private_side_gate"] = deepcopy(
            self.minimal_config["cameras"]["front_door"]
        )
        self.minimal_config["camera_groups"] = {
            "entrance": {"cameras": ["front_door"]},
            "overlap": {"cameras": ["front_door", "private_side_gate"]},
        }
        self.minimal_config["go2rtc"] = {
            "streams": {
                "front_door": "front-source",
                "private_side_gate": "other-source",
            }
        }
        self.minimal_config["auth"] = {"roles": {"staff": ["private_side_gate"]}}
        User.create(
            username="person",
            password_hash="",
            role="viewer",
            camera_groups=["entrance"],
        )
        User.create(username="unassigned", password_hash="", role="viewer")
        stats = Mock()
        stats.get_latest_stats.return_value = {
            "cameras": {
                "front_door": {"camera_fps": 3},
                "private_side_gate": {"camera_fps": 7},
            },
            "camera_fps": 10,
        }
        self.app = self.create_app(stats, enforce_default_admin=True)
        self.app.dependency_overrides.clear()

    def test_config_and_stats(self):
        with AuthTestClient(self.app) as client:
            for user, cameras, groups, fps in (
                ("person", ["front_door"], ["entrance"], 3),
                ("unassigned", [], [], 0),
            ):
                with self.subTest(user=user):
                    headers = {"remote-user": user, "remote-role": "viewer"}
                    response = client.get("/config", headers=headers)
                    self.assertEqual(response.status_code, 200)
                    data = response.json()
                    self.assertEqual(list(data["camera_groups"]), groups)
                    self.assertEqual(list(data["cameras"]), cameras)
                    self.assertEqual(list(data["go2rtc"]["streams"]), cameras)
                    self.assertFalse(data["birdseye"]["enabled"])
                    self.assertNotIn("private_side_gate", response.text)
                    stats = client.get("/stats", headers=headers).json()
                    self.assertEqual(list(stats["cameras"]), cameras)
                    self.assertEqual(stats["camera_fps"], fps)
                    self.assertEqual(
                        client.get("/metrics", headers=headers).status_code, 403
                    )
            # The projection did not mutate the live configuration.
            self.assertIn("overlap", client.get("/config").json()["camera_groups"])

    def test_default_list_scope_is_empty_or_assigned(self):
        for camera in ("front_door", "private_side_gate"):
            self.insert_mock_event(f"event_{camera}", camera=camera)
            self.insert_mock_review_segment(f"review_{camera}", camera=camera)
            case = ExportCase.create(
                id=camera, name=camera, created_at=100, updated_at=100
            )
            Export.create(
                id=f"export_{camera}",
                in_progress=False,
                camera=camera,
                export_case=case,
                date=100,
                name=camera,
                video_path=f"{camera}.mp4",
                thumb_path=f"{camera}.webp",
            )
        self.insert_mock_recording("rec")
        with AuthTestClient(self.app) as client:
            for user, expected in (("person", ["front_door"]), ("unassigned", [])):
                headers = {"remote-user": user, "remote-role": "viewer"}
                for path in (
                    "/events",
                    "/events/explore",
                    "/review",
                    "/exports",
                    "/cases",
                ):
                    with self.subTest(user=user, path=path):
                        response = client.get(path, headers=headers)
                        self.assertEqual(response.status_code, 200)
                        key = "id" if path == "/cases" else "camera"
                        self.assertEqual(
                            [row[key] for row in response.json()], expected
                        )
                response = client.get("/recordings/summary", headers=headers)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(bool(response.json()), bool(expected))
