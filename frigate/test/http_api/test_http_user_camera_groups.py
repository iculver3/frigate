"""Admin API tests for viewer group assignments."""

from unittest.mock import Mock

from frigate.models import User
from frigate.test.http_api.base_http_test import AuthTestClient, BaseTestHttp


class TestUserCameraGroups(BaseTestHttp):
    def setUp(self):
        super().setUp([User])
        self.minimal_config["auth"] = {"roles": {"staff": ["front_door"]}}
        self.minimal_config["camera_groups"] = {
            "exterior": {"cameras": ["front_door"]},
            "interior": {"cameras": []},
        }
        app = self.create_app()
        app.config_publisher = Mock()
        self.client = self.enterContext(AuthTestClient(app))
        self.create_body = {"username": "alex", "password": "group-assignment-test"}

    def test_create_list_edit_and_revoke(self):
        self.assertEqual(
            self.client.post("/users", json=self.create_body).status_code, 200
        )
        self.assertEqual(
            self.client.get("/users").json(),
            [{"username": "alex", "role": "viewer", "camera_groups": []}],
        )
        for groups in (["exterior", "interior", "exterior"], []):
            expected = list(dict.fromkeys(groups))
            self.assertEqual(
                self.client.put(
                    "/users/alex/role", json={"role": "viewer", "camera_groups": groups}
                ).status_code,
                200,
            )
            self.assertEqual(
                self.client.get("/users").json()[0]["camera_groups"], expected
            )
            self.assertEqual(
                self.client.put(
                    "/users/alex/role", json={"role": "viewer"}
                ).status_code,
                200,
            )
            self.assertEqual(User.get_by_id("alex").camera_groups, expected)

    def test_role_changes_clear_assignments(self):
        self.assertEqual(
            self.client.post(
                "/users", json={**self.create_body, "camera_groups": ["interior"]}
            ).status_code,
            200,
        )
        for role in ("staff", "admin", "viewer"):
            self.assertEqual(
                self.client.put("/users/alex/role", json={"role": role}).status_code,
                200,
            )
            user = User.get_by_id("alex")
            self.assertEqual((user.role, user.camera_groups), (role, []))

    def test_invalid_writes_do_not_modify_existing_assignments(self):
        self.assertEqual(
            self.client.post(
                "/users", json={**self.create_body, "camera_groups": ["interior"]}
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.post("/users", json=self.create_body).status_code, 409
        )
        for role, group in (
            ("viewer", "missing"),
            ("admin", "interior"),
            ("staff", "interior"),
        ):
            body = {"role": role, "camera_groups": [group]}
            self.assertEqual(
                self.client.put("/users/alex/role", json=body).status_code, 400
            )
            self.assertEqual(
                self.client.post(
                    "/users", json={**self.create_body, **body, "username": "other"}
                ).status_code,
                400,
            )
        self.assertEqual(
            self.client.put("/users/other/role", json={"role": "viewer"}).status_code,
            404,
        )
        self.assertEqual(
            self.client.put("/users/admin/role", json={"role": "viewer"}).status_code,
            403,
        )
        self.assertEqual(
            self.client.get("/users").json(),
            [{"username": "alex", "role": "viewer", "camera_groups": ["interior"]}],
        )

    def test_management_requires_admin(self):
        for role in ("viewer", "staff"):
            headers = {"remote-user": "alex", "remote-role": role}
            self.assertEqual(
                self.client.get("/users", headers=headers).status_code, 403
            )
            self.assertEqual(
                self.client.post(
                    "/users", json=self.create_body, headers=headers
                ).status_code,
                403,
            )
            self.assertEqual(
                self.client.put(
                    "/users/alex/role",
                    json={"role": "viewer", "camera_groups": ["interior"]},
                    headers=headers,
                ).status_code,
                403,
            )
        self.assertEqual(User.select().count(), 0)
